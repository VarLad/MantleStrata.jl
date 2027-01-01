# CUDA GPU backend for Qwen4 using Mantle.jl + KernelAbstractions.jl.
# Single-token forward (prefill loops tokens; logits are identical to the CPU reference).

const KV_MODE_INT = Dict(:f32 => 0, :f16 => 1, :q8 => 2, :q4 => 3, :q5 => 4, :q2 => 5)

struct GpuTables
    iq1s::Any
    iq2xsg::Any
    iq2xxsg::Any
    iq2sg::Any
    iq3xxsg::Any
    iq3sg::Any
    ksigns::Any
    kv4nl::Any
    tqlut::Any
end

mutable struct GPUContext
    dev::Any
    tables::GpuTables
    tables_host::Any
    ops::Any
end

gpu_context() = Base.invokelatest(gpu_context, backend_for(:vulkan))
function gpu_context(ops)
    Base.invokelatest(backend_functional, ops) || error("$(typeof(ops)) GPU backend is not functional")
    dev = Base.invokelatest(backend_device, ops)
    backend_register_device!(dev, ops)
    function up(x)
        Mantle.devicearray(dev, x)
    end
    tabs = GpuTables(up(collect(IQ1S_GRID)), up(collect(IQ2XS_GRID)), up(collect(IQ2XXS_GRID)),
                     up(collect(IQ2S_GRID)), up(collect(IQ3XXS_GRID)), up(collect(IQ3S_GRID)),
                     up(collect(KSIGNS_IQ2XS)), up(collect(KVALUES_IQ4NL)), up(collect(vec(TQ_LUT))))
    return GPUContext(dev, tabs, nothing, ops)
end

mutable struct GpuShortlist
    ids::Vector{Int32}
    in_set::BitVector
    buf::Any
    used::Bool
end

struct GpuTensor
    ty::GgmlType
    cols::Int
    rows::Int
    scale::Float32
    data::Any
    f32direct::Bool
    be::Int
    bb::Int
    bpr::Int
    nbytes::Int
    byteoff::Int
end

function gpu_bytes_meta(t::Tensor)
    if t.ty in (F32, F16, BF16, F8E4M3)
        t.cols % 32 == 0 || return nothing
        return (32, block_bytes(t.ty) * 32, t.cols ÷ 32, tensor_nbytes(t))
    end
    be = block_elems(t.ty); bb = block_bytes(t.ty)
    t.cols % be == 0 || return nothing
    return (be, bb, t.cols ÷ be, tensor_nbytes(t))
end

struct GpuRecurrentState
    conv::Any
    s::Any
end
struct GpuAttnState
    k::Any
    v::Any
    pool::Any
    window::Int
    k_mode::Int
    v_mode::Int
    k_rowbytes::Int
    v_rowbytes::Int
end
mutable struct GPUState
    layers::Vector{Any}
    pos::Int
    rope_pos::Vector{Int}
    ple_hist::Any
    ple_prev::Vector{Int}
    ctx::Int
    last_hid::Any
    mtp::Any
end

mutable struct GPUSnapshot
    layers::Vector{Any}
    pos::Int
    rope_pos::Vector{Int}
    ple_hist::Any
    ple_prev::Vector{Int}
    ctx::Int
end

mutable struct GPUMtp
    kv::GpuAttnState
    pos::Int
    pend::Vector{Int}
    pend_hids::Vector{Any}
    adapt_window::Int
    adapt_skip::Int
end

mutable struct GPUModel
    m::Model
    ctxgpu::GPUContext
    opts::EngineOptions
    ctx::Int
    dense::Dict{String,GpuTensor}
    small::Dict{String,Any}
    scratch::Any
    scratch_len::Int
    dummy1::Any
    kv_k_mode::Int
    kv_v_mode::Int
    expert_pool::Any
    expert_stride::Int
    expert_off_gate::Int
    expert_off_up::Int
    expert_off_down::Int
    expert_max_gate::Int
    expert_max_up::Int
    expert_max_down::Int
    expert_nslots::Int
    expert_owner::Vector{Union{Nothing,Tuple{Int,Int}}}
    expert_owner_slot::Dict{Tuple{Int,Int},Int}
    expert_free::Vector{Int}
    expert_counts::Vector{Float32}
    expert_long::Vector{Float32}
    expert_prompt::Vector{Float32}
    expert_steady::Float32
    expert_profile::Union{Nothing,String}
    expert_fixed::Bool
    expert_recorded::Bool
    expert_tokens::Int
    expert_adapt_every::Int
    expert_adapt_swaps::Int
    expert_swaps::Int
    expert_hits::Int
    expert_misses::Int
    expert_stage::Any
    expert_stage_n::Int
    expert_stage_next::Int
    expert_cpu_frac::Float64
    expert_cpu_unsampled::Int
    expert_cpu_time::Float64
    expert_gpu_time::Float64
    expert_tail_picks::Int
    expert_tail_dropped::Int
    expert_arena::Bool
    has_mtp::Bool
    in_prefill::Bool
    # Optional batch-prefill/verify scratch cache
    batch_cache::Dict{Any,Any}
    short::Union{Nothing,GpuShortlist}
    expert_table_host::Vector{Int32}
    expert_table_dev::Any
    # Per-layer expert layouts and byte bases of packed resident slots.
    expert_layer_stride::Vector{Int}
    expert_layer_off_up::Vector{Int}
    expert_layer_off_down::Vector{Int}
    expert_slot_base::Vector{Int}
    expert_layer_slots::Vector{Vector{Int}}
end

function expert_cache_dir()
    base = get(ENV, "XDG_CACHE_HOME", "")
    if isempty(base)
        base = joinpath(get(ENV, "HOME", tempdir()), ".cache")
    end
    d = joinpath(base, "rusting_strata")
    try mkpath(d) catch end
    return d
end

gv(dev, x) = x

function gpu_f32_zeros(dev, n::Int)
    n <= 0 && return Mantle.devicearray(dev, Float32, (max(n, 0),))
    a = Mantle.devicearray(dev, Float32, (n,))
    gpu_launch!(dev, 256, zero_kernel!, a, n; ndrange = n)
    return a
end

function gpu_f32_from(dev, v::AbstractVector{Float32})
    Mantle.devicearray(dev, Vector{Float32}(v))
end

function gpu_f32_from(dev, v::AbstractVector)
    Mantle.devicearray(dev, Float32.(collect(v)))
end

function gpu_to_host(dev, a)
    backend_synchronize_device(dev)
    return Vector{Float32}(Array(a))
end

function gpu_pin_host(gm::GPUModel, key::Symbol, n::Int, ::Type{T}=Float32) where T
    hp = get(gm.batch_cache, key, nothing)
    if hp === nothing || !(hp isa Vector{T}) || length(hp) < n
        hp = Base.invokelatest(backend_pinned_vector, gm.ctxgpu.ops, T, n)
        gm.batch_cache[key] = hp
    end
    return hp
end

function gpu_upload_async!(gm::GPUModel, hostkey::Symbol, devkey::Symbol, vec::Vector{Float32})
    n = length(vec)
    dev = gm.ctxgpu.dev
    hp = gpu_pin_host(gm, hostkey, n)
    @inbounds copyto!(hp, 1, vec, 1, n)
    buf = get(gm.batch_cache, devkey, nothing)
    if buf === nothing || length(buf) < n
        buf = Mantle.devicearray(dev, Float32, (n,))
        gm.batch_cache[devkey] = buf
    end
    Base.invokelatest(backend_async_copy_to_device!, gm.ctxgpu.ops, buf, hp, n)
    return buf
end

function gpu_upload_async!(gm::GPUModel, hostkey::Symbol, devkey::Symbol, vec::AbstractVector{T}) where {T}
    n = length(vec)
    dev = gm.ctxgpu.dev
    hp = gpu_pin_host(gm, hostkey, n, T)
    @inbounds copyto!(hp, 1, vec, 1, n)
    buf = get(gm.batch_cache, devkey, nothing)
    if buf === nothing || length(buf) < n || eltype(buf) != T
        buf = Mantle.devicearray(dev, Vector{T}(vec))
        gm.batch_cache[devkey] = buf
    end
    Base.invokelatest(backend_async_copy_to_device!, gm.ctxgpu.ops, buf, hp, n)
    return buf
end

function gpu_to_host_pinned(gm::GPUModel, a, key::Symbol = :__d2h)
    n = length(a)
    T = eltype(a)
    hp = gpu_pin_host(gm, key, n, T)
    Base.invokelatest(backend_async_copy_from_device!, gm.ctxgpu.ops, hp, a, n)
    Base.invokelatest(backend_synchronize, gm.ctxgpu.ops)
    return Vector{T}(view(hp, 1:n))
end

function gpu_to_host_pair(gm::GPUModel, a1, a2, k1::Symbol, k2::Symbol)
    n1 = length(a1); n2 = length(a2)
    hp1 = gpu_pin_host(gm, k1, n1, eltype(a1))
    hp2 = gpu_pin_host(gm, k2, n2, eltype(a2))
    ops = gm.ctxgpu.ops
    Base.invokelatest(backend_async_copy_from_device!, ops, hp1, a1, n1)
    Base.invokelatest(backend_async_copy_from_device!, ops, hp2, a2, n2)
    Base.invokelatest(backend_synchronize, ops)
    return Vector{eltype(a1)}(view(hp1, 1:n1)), Vector{eltype(a2)}(view(hp2, 1:n2))
end

function gpu_upload_vec!(gm::GPUModel, key::String, name::String)
    haskey(gm.small, key) && return gm.small[key]
    t = get_tensor(gm.m.w, name)
    host = tensor_to_f32(t)
    a = Mantle.devicearray(gm.ctxgpu.dev, host)
    gm.small[key] = a
    return a
end

gpu_vec_layer(gm::GPUModel, il::Integer, suffix::String) =
    gpu_upload_vec!(gm, "blk.$il.$suffix", "blk.$il.$suffix")
gpu_vec_name(gm::GPUModel, name::String) =
    gpu_upload_vec!(gm, name, name)

function gpu_tensor_meta(t::Tensor)
    if t.ty == F32 && t.scale == 1.0f0
        return (true, 0, 0, 0, t.rows * t.cols * 4)
    end
    if t.ty in (F32, F16, BF16, F8E4M3)
        cols_ok = t.cols % 32 == 0
        be = 32
        bb = block_bytes(t.ty) * 32
        bpr = t.cols ÷ 32
        return (false, be, bb, bpr, tensor_nbytes(t))
    end
    be = block_elems(t.ty)
    bb = block_bytes(t.ty)
    t.cols % be == 0 || error("GPU dequant: cols $(t.cols) not divisible by $be for $(t.ty)")
    return (false, be, bb, t.cols ÷ be, tensor_nbytes(t))
end

function gpu_upload_tensor(dev, t::Tensor; force_bytes::Bool=false)
    direct, be, bb, bpr, nb = gpu_tensor_meta(t)
    if direct && !force_bytes
        n = t.cols * t.rows
        ptr = Ptr{Float32}(tensor_ptr(t))
        host = unsafe_wrap(Array, ptr, (t.cols, t.rows); own=false)
        data = Mantle.devicearray(dev, host)
        return GpuTensor(t.ty, t.cols, t.rows, t.scale, data, true, 0, 0, 0, nb, 0)
    else
        nb = tensor_nbytes(t)
        ptr = tensor_ptr(t)
        host = unsafe_wrap(Array, ptr, nb; own=false)
        data = Mantle.devicearray(dev, host)
        return GpuTensor(t.ty, t.cols, t.rows, t.scale, data, false, be, bb, bpr, nb, 0)
    end
end

function dense_names(m::Model)
    c = m.cfg
    w = m.w
    names = String[]
    n_layers = c.n_layer + (m.cfg.n_nextn > 0 ? 1 : 0)
    # Also detect an in-file nextn block even when n_nextn metadata is 0 (tests).
    if has_tensor(w, "blk.$(c.n_layer).nextn.eh_proj.weight")
        n_layers = max(n_layers, c.n_layer + 1)
    end
    suffixes = [
        "attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight", "ssm_out.weight",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "indexer.k_proj.weight", "indexer.q_proj.weight",
        "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
        "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
        "ple_key.weight", "ple_value.weight",
        "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        "ffn_gate_inp_shexp.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "nextn.eh_proj.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight",
    ]
    for il in 0:(n_layers - 1)
        for s in suffixes
            if has_tensor(w, "blk.$il.$s")
                push!(names, "blk.$il.$s")
            end
        end
    end
    for s in ("output_hc_down.weight", "output_hc_up.weight")
        has_tensor(w, s) && push!(names, s)
    end
    push!(names, has_tensor(w, "output.weight") ? "output.weight" : "token_embd.weight")
    return unique(names)
end

function build_gpu_shortlist(m::Model, dev)
    c = m.cfg
    c.n_vocab <= 65536 && return nothing
    has_tensor(m.w, "output.weight") || return nothing
    outt = get_tensor(m.w, "output.weight")
    outt.ty in (F32, F16, BF16, F8E4M3) && return nothing
    tv = gget(m.w.g, "tokenizer.ggml.tokens")
    tv === nothing && return nothing
    arr = as_arr(tv)
    arr === nothing && return nothing
    length(arr) == c.n_vocab || return nothing
    ids = Int32[]
    in_set = falses(c.n_vocab)
    for (i, v) in enumerate(arr)
        idx = i - 1
        s = as_str(v)
        s === nothing && return nothing
        keep = idx < 4096 || startswith(s, "<|") || s == "<think>" || s == "</think>"
        if !keep
            raw = UInt8[]
            mapped = true
            for ch in s
                b = get(GPT2_C2B, ch, nothing)
                if b === nothing
                    mapped = false
                    break
                end
                push!(raw, b)
            end
            mapped || (raw = Vector{UInt8}(codeunits(s)))
            if isvalid(String, raw)
                txt = String(raw)
                keep = all(ch -> (Int(ch) <= 0x03FF || (0x2000 <= Int(ch) <= 0x2BFF)), txt)
            else
                keep = length(raw) <= 2
            end
        end
        if keep
            push!(ids, Int32(idx))
            in_set[idx + 1] = true
        end
    end
    (isempty(ids) || length(ids) >= c.n_vocab * 4 ÷ 5) && return nothing
    buf = Mantle.devicearray(dev, ids)
    return GpuShortlist(ids, in_set, buf, true)
end

function shortlist_note_tokens!(gm::GPUModel, tokens::AbstractVector{<:Integer})
    sl = gm.short
    (sl === nothing || !sl.used || isempty(tokens)) && return
    oob = 0
    for t in tokens
        (t >= 0 && t + 1 <= length(sl.in_set) && sl.in_set[t + 1]) || (oob += 1)
    end
    if length(tokens) > 64
        if oob > 4 && oob * 20 > length(tokens)
            sl.used = false
        end
    elseif oob > 4
        sl.used = false
    end
    return
end

function gpu_matvec_short_dev(gm::GPUModel, gt::GpuTensor, x, sl::GpuShortlist)
    dev = gm.ctxgpu.dev
    cols = gt.cols; nsel = length(sl.ids)
    tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
    qs = get(gm.small, "__q8_q", nothing)
    if qs === nothing || length(qs) < cols
        qs = Mantle.devicearray(dev, UInt8, (cols,)); gm.small["__q8_q"] = qs
    end
    qd = get(gm.small, "__q8_d", nothing)
    if qd === nothing || length(qd) < cols ÷ 32
        qd = Mantle.devicearray(dev, Float32, (cols ÷ 32,)); gm.small["__q8_d"] = qd
    end
    quant_q8_kernel!(dev, 64)(qs, qd, x, cols; ndrange = cld(cols ÷ 32, 256) * 256)
    out = Mantle.devicearray(dev, Float32, (nsel,))
    sbb = (256 ÷ gt.be) * gt.bb
    bt = Symbol(gm.opts.backend)
    q8_gemv_rows_kernel!(dev, 256)(out, gt.data, gt.byteoff, qs, qd, sl.buf, nsel, cols,
        gt.bpr * gt.bb, sbb, gt.scale, 0, 0, Val(Int(gt.ty)), Val(bt), tabs...;
        ndrange = cld(nsel, 8) * 256)
    return out
end

function shortlist_full_logits(gm::GPUModel, gt::GpuTensor, x, vals)
    sl = gm.short
    full = fill(-Inf32, gm.m.cfg.n_vocab)
    @inbounds for i in eachindex(sl.ids)
        full[Int(sl.ids[i]) + 1] = vals[i]
    end
    return full
end

function gpu_head_logits(gm::GPUModel, gt::GpuTensor, x; shortlist::Bool=false)
    dev = gm.ctxgpu.dev
    sl = gm.short
    if shortlist && sl !== nothing && sl.used && q8_gemv_supported(gt.ty) && gt.cols % 256 == 0
        devvals = gpu_matvec_short_dev(gm, gt, x, sl)
        vals = gpu_to_host(dev, devvals)
        return shortlist_full_logits(gm, gt, x, vals)
    end
    return gpu_to_host(dev, gpu_matvec(gm, gt, x))
end

function gpu_head_logits_batch!(gm::GPUModel, gt::GpuTensor, H_b, T::Int; shortlist::Bool=false)
    dev = gm.ctxgpu.dev
    c = gm.m.cfg
    sl = gm.short
    n = c.n_embd
    if shortlist && sl !== nothing && sl.used && q8_gemv_supported(gt.ty) && gt.cols % 256 == 0 && T > 1
        nsel = length(sl.ids)
        cols = gt.cols
        qs = batch_ws!(gm, :head_short_qs, UInt8, T * cols)
        qd = batch_ws!(gm, :head_short_qd, Float32, T * (cols ÷ 32))
        quant_q8_rows_kernel!(dev, 256)(qs, qd, H_b, cols, T;
            ndrange = cld(T * (cols ÷ 32), 256) * 256)
        out = Mantle.devicearray(dev, Float32, (T * nsel,))
        sbb = (256 ÷ gt.be) * gt.bb
        bt = Symbol(gm.opts.backend)
        tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
        for t in 0:(T - 1)
            q8_gemv_rows_kernel!(dev, 256)(out, gt.data, gt.byteoff, qs, qd, sl.buf, nsel, cols,
                gt.bpr * gt.bb, sbb, gt.scale, t * cols, t * nsel, Val(Int(gt.ty)), Val(bt), tabs...;
                ndrange = cld(nsel, 8) * 256)
        end
        vals_h = gpu_to_host(dev, out)
        res = Vector{Vector{Float32}}(undef, T)
        for t in 0:(T - 1)
            full = fill(-Inf32, c.n_vocab)
            off = t * nsel
            @inbounds for i in 1:nsel
                full[Int(sl.ids[i]) + 1] = vals_h[off + i]
            end
            res[t + 1] = full
        end
        return res
    end
    if q8_gemv_supported(gt.ty) && gt.cols % 256 == 0 && gt.cols >= 1024 &&
       (shortlist ? (sl !== nothing && sl.used) : true)
        res = Vector{Vector{Float32}}(undef, T)
        tmp = Mantle.devicearray(dev, Float32, (gt.cols,))
        for t in 0:(T - 1)
            copy_slice_kernel!(dev, 256)(tmp, 0, H_b, t * gt.cols, gt.cols; ndrange = gt.cols)
            res[t + 1] = gpu_head_logits(gm, gt, tmp; shortlist=shortlist)
        end
        return res
    end
    loc_gpu = gpu_matmul_new(gm, gt, H_b, T)
    loc_host = Array(loc_gpu)
    nv = length(loc_host) ÷ T
    res = Vector{Vector{Float32}}(undef, T)
    for i in 0:(T - 1)
        res[i + 1] = Float32.(loc_host[(i * nv + 1):((i + 1) * nv)])
    end
    return res
end

function gpu_model_load(m::Model; opts::EngineOptions=EngineOptions(), ctx::Int=opts.ctx,
                        kv::Symbol=opts.kv, k_mode=nothing, v_mode=nothing, backend=nothing)
    ops = backend === nothing ? backend_for(Symbol(opts.backend)) : backend
    return Base.invokelatest(_gpu_model_load_impl, m; opts=opts, ctx=ctx, kv=kv,
                             k_mode=k_mode, v_mode=v_mode, backend=ops)
end

function _gpu_model_load_impl(m::Model; opts::EngineOptions=EngineOptions(), ctx::Int=opts.ctx,
                              kv::Symbol=opts.kv, k_mode=nothing, v_mode=nothing, backend=nothing)
    c = m.cfg
    ops = backend
    ctxgpu = Base.invokelatest(gpu_context, ops)
    dev = ctxgpu.dev
    km = k_mode === nothing ? kv : k_mode
    vm = v_mode === nothing ? kv : v_mode
    dense = Dict{String,GpuTensor}()
    for name in dense_names(m)
        has_tensor(m.w, name) || continue
        t = get_tensor(m.w, name)
        dense[name] = gpu_upload_tensor(dev, t)
    end
    # scratch for quantized matvec / batched matmul dequantization
    maxcols = max(c.n_embd, c.hc_n * c.n_embd, c.ssm_d_inner, c.n_ff_exp, c.n_ff_shexp, c.n_ff)
    maxcols = max(maxcols, 1)
    scratch_rows = 128
    scratch = Mantle.devicearray(dev, Float32, (scratch_rows * maxcols,))
    dummy1 = gpu_f32_zeros(dev, 1)
    kmi = KV_MODE_INT[km]; vmi = KV_MODE_INT[vm]
    has_mtp = has_tensor(m.w, "blk.$(c.n_layer).nextn.eh_proj.weight") ||
              any(k -> occursin(".nextn.eh_proj.", k), keys(m.w.g.tensors)) ||
              (m.w.aux !== nothing && any(k -> occursin(".nextn.eh_proj.", k), keys(m.w.aux.tensors)))
    # --- expert placement (ExpertCache equivalent) ---
    n_layer = c.n_layer
    moe_layers = Int[il for il in 0:(n_layer - 1) if is_moe_layer(c, il) || has_layer_tensor(m.w, il, "ffn_gate_exps.weight")]
    if has_mtp && has_layer_tensor(m.w, n_layer, "ffn_gate_exps.weight") && has_layer_tensor(m.w, n_layer, "ffn_up_exps.weight") && has_layer_tensor(m.w, n_layer, "ffn_down_exps.weight")
        push!(moe_layers, n_layer)
    end
    nL = n_layer + (has_mtp ? 1 : 0)
    layer_stride = zeros(Int, nL)
    layer_off_up = zeros(Int, nL)
    layer_off_down = zeros(Int, nL)
    maxg = 0; maxu = 0; maxd = 0
    ne = max(c.n_expert, 1)
    function expert_component_bytes(il::Int, name::String)
        has_layer_tensor(m.w, il, name) || return 0
        t = tensor_expert(layer_tensor(m.w, il, name), 0, ne)
        return tensor_nbytes(t)
    end
    for il in moe_layers
        gb = expert_component_bytes(il, "ffn_gate_exps.weight")
        ub = expert_component_bytes(il, "ffn_up_exps.weight")
        db = expert_component_bytes(il, "ffn_down_exps.weight")
        # Align each matrix inside a slot so packed 32-bit reads stay aligned.
        ag = (gb + 255) & ~255
        au = (ub + 255) & ~255
        ad = (db + 255) & ~255
        layer_stride[il + 1] = ag + au + ad
        layer_off_up[il + 1] = ag
        layer_off_down[il + 1] = ag + au
        maxg = max(maxg, ag); maxu = max(maxu, au); maxd = max(maxd, ad)
    end
    stride = maxg + maxu + maxd
    total_experts = length(moe_layers) * ne
    freeb = Base.invokelatest(backend_free_memory, ops)
    margin = opts.vram_margin * 1024 * 1024
    attn_main = count(i -> c.layers[i] != :delta, 1:c.n_layer)
    mtp_attn = (has_mtp && opts.mtp > 0) ? 1 : 0
    krb = kv_rowbytes(KV_MODE_INT[km], c.head_dim) * c.n_head_kv
    vrb = kv_rowbytes(KV_MODE_INT[vm], c.head_dim) * c.n_head_kv
    kvbytes = (attn_main + mtp_attn) * opts.ctx * (krb + vrb)
    # Prefill uses a transient slab of up to `chunk` rows; reserve a conservative share.
    # Reserve the transient prefill workspace (coopmat F16 buffers, quantized
    # rows, MoE staging and batch scratch). The reference reserves ~1.1 GiB for
    # its prefill slab on this model; ours grows per-token batch workspaces and
    # Mantle graph scratch, so leave a little more headroom.
    reserve = margin + kvbytes + (1400 << 20)
    budget = max(0, freeb - reserve)
    env_exp = get(ENV, "STRATA_EXPERT_MB", "")
    if !isempty(env_exp)
        try
            budget = max(0, round(Int, parse(Float64, env_exp) * 1024 * 1024))
        catch
        end
    end
    stage_n = stride > 0 && budget > 16 * stride ? 16 :
              (stride > 0 && budget > 4 * stride ? 4 : (stride > 0 && budget > stride ? 1 : 0))
    stage_bytes = stage_n * stride
    pool_budget = max(0, budget - stage_bytes)
    # routing profile
    fixed = opts.fixed_experts || get(ENV, "STRATA_FIXED_EXPERTS", "0") == "1"
    profile_path = nothing
    n_count_layers = n_layer + (has_mtp ? 1 : 0)
    counts = zeros(Float32, n_count_layers * ne)
    long = zeros(Float32, n_count_layers * ne)
    if !fixed
        profile_path = joinpath(expert_cache_dir(), "profile-$(c.arch)-$(n_layer)x$(c.n_expert)-$(length(m.w.g.tensors)).f32")
        if isfile(profile_path)
            try
                raw = read(profile_path)
                nf = length(raw) ÷ 4
                main_n = n_layer * ne
                if nf >= main_n
                    ncopy = min(nf, length(long))
                    vals = reinterpret(Float32, raw[1:(4 * ncopy)])
                    copyto!(long, view(vals, 1:ncopy))
                end
            catch
            end
        end
        steady = Float32((c.n_expert_used * 8) / (1.0 - 0.95))
        for il in 0:(n_count_layers - 1)
            r = (il * ne + 1):((il + 1) * ne)
            s = sum(view(long, r))
            if s > 0
                for i in r
                    counts[i] = long[i] * steady / s
                end
            end
        end
    else
        counts .= 0.0f0; long .= 0.0f0
    end
    steady = Float32((c.n_expert_used * 8) / (1.0 - 0.95))
    # Select resident experts by profile value per byte, each layer drawing from its own pool.
    layer_experts = [Int[] for _ in 1:nL]
    layer_has_profile = [false for _ in 1:nL]
    for il in moe_layers
        r = (il * ne + 1):((il + 1) * ne)
        layer_has_profile[il + 1] = sum(view(counts, r)) > 0
    end
    use_profile = !fixed && any(layer_has_profile)
    if use_profile
        order_by_layer = Vector{Vector{Int}}(undef, nL)
        for il in 0:(nL - 1)
            ev = collect(0:(ne - 1))
            sort!(ev; by = e -> (-counts[il * ne + e + 1], e))
            order_by_layer[il + 1] = ev
        end
        nexti = ones(Int, nL)
        used = 0
        while true
            best_l = 0; bestv = -1.0
            for il in moe_layers
                l = il + 1
                st = layer_stride[l]
                st > 0 || continue
                nexti[l] > ne && continue
                used + st <= pool_budget || continue
                e = order_by_layer[l][nexti[l]]
                v = counts[il * ne + e + 1] / Float64(st)
                if v > bestv || (v == bestv && (best_l == 0 || l < best_l))
                    bestv = v; best_l = l
                end
            end
            best_l == 0 && break
            il = best_l - 1
            e = order_by_layer[best_l][nexti[best_l]]
            push!(layer_experts[best_l], e)
            nexti[best_l] += 1
            used += layer_stride[best_l]
        end
    else
        # No profile (or fixed experts): fill slot capacity round-robin over layers.
        used = 0
        nexti = zeros(Int, nL)
        changed = true
        while changed
            changed = false
            for il in moe_layers
                l = il + 1
                st = layer_stride[l]
                nexti[l] >= ne && continue
                used + st <= pool_budget || continue
                push!(layer_experts[l], nexti[l])
                nexti[l] += 1
                used += st
                changed = true
            end
        end
    end
    # Flatten per-layer selections into global slot ids.
    owner = Union{Nothing,Tuple{Int,Int}}[]
    owner_slot = Dict{Tuple{Int,Int},Int}()
    slot_base = Int[]
    layer_slots = [Int[] for _ in 1:nL]
    pool_bytes = 0
    for il in moe_layers
        l = il + 1
        st = layer_stride[l]
        for e in layer_experts[l]
            push!(owner, (il, e))
            slot = length(owner)
            owner_slot[(il, e)] = slot
            push!(slot_base, pool_bytes)
            push!(layer_slots[l], slot)
            pool_bytes += st
        end
    end
    nslots = length(owner)
    pool = nslots > 0 ? Mantle.devicearray(dev, UInt8, (pool_bytes,)) : Mantle.devicearray(dev, UInt8, (0,))
    stage = stage_n > 0 ? Mantle.devicearray(dev, UInt8, (stage_bytes,)) : Mantle.devicearray(dev, UInt8, (0,))
    free_slots = Int[]
    arena_flag = haskey(m.w.g.meta, "_arena")
    short = build_gpu_shortlist(m, dev)
    tbl_len = (n_layer + (has_mtp ? 1 : 0)) * ne
    tbl_host = zeros(Int32, tbl_len)
    tbl_dev = Mantle.devicearray(dev, tbl_host)
    gm = GPUModel(m, ctxgpu, opts, ctx, dense, Dict{String,Any}(), scratch, scratch_rows * maxcols,
                  dummy1, kmi, vmi, pool, stride, 0, maxg, maxg + maxu,
                  maxg, maxu, maxd, nslots, owner, owner_slot,
                  free_slots, counts, long, zeros(Float32, length(counts)), steady,
                  profile_path, fixed, false, 0, 8, 16, 0, 0, 0,
                  stage, stage_n, 1, opts.cpu_frac >= 0 ? opts.cpu_frac : 0.5, 0,
                  0.0, 0.0, 0, 0, arena_flag, has_mtp, false,
                  Dict{Tuple{Int,Int},Any}(), short, tbl_host, tbl_dev,
                  layer_stride, layer_off_up, layer_off_down, slot_base, layer_slots)
    for slot in 1:nslots
        il, e = gm.expert_owner[slot]
        copy_expert_to_slot!(gm, il, e, slot)
    end
    sync_expert_table!(gm)
    opts.verbose && println(stderr, "experts: $(length(moe_layers)) MoE layers, $nslots/$(total_experts) slots in VRAM ($(round(pool_bytes/2^20, digits=1)) MB), stage $stage_n")
    return gm
end

function gpu_state_new(gm::GPUModel; ctx::Int=gm.ctx, ku::Union{Nothing,Symbol}=nothing, vu::Union{Nothing,Symbol}=nothing)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    km = ku === nothing ? gm.kv_k_mode : KV_MODE_INT[ku]
    vm = vu === nothing ? gm.kv_v_mode : KV_MODE_INT[vu]
    channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state
    layers = Any[]
    for il in 0:(c.n_layer - 1)
        if c.layers[il + 1] == :delta
            conv = gpu_f32_zeros(dev, (c.ssm_conv - 1) * channels)
            s = gpu_f32_zeros(dev, c.ssm_dt_rank * ssm_dv(c) * c.ssm_d_state)
            push!(layers, GpuRecurrentState(conv, s))
        else
            window = (c.idx_top_k == 0 && get(c.swa, il + 1, false)) ? c.n_swa : 0
            krb = kv_rowbytes(km, c.head_dim) * c.n_head_kv
            vrb = kv_rowbytes(vm, c.head_dim) * c.n_head_kv
            k = Mantle.devicearray(dev, UInt8, (max(1, ctx * krb),))
            v = Mantle.devicearray(dev, UInt8, (max(1, ctx * vrb),))
            pool = if c.idx_top_k > 0 && has_layer_tensor(gm.m.w, il, "indexer.k_proj.weight")
                gpu_f32_zeros(dev, ((ctx + 3) ÷ 4 + 2) * c.idx_head_dim)
            else
                dummy = gpu_f32_zeros(dev, 1)
                dummy
            end
            push!(layers, GpuAttnState(k, v, pool, window, km, vm, krb, vrb))
        end
    end
    hlen = c.hc_n * c.n_embd
    hist = c.n_embd_ple > 0 ? gpu_f32_zeros(dev, PLE_HIST * hlen) : gpu_f32_zeros(dev, 1)
    lh = gpu_f32_zeros(dev, 1)
    mtp = (gm.has_mtp && gm.opts.mtp > 0) ? gpu_mtp_new(gm; ctx=ctx) : nothing
    return GPUState(layers, 0, [0, 0, 0, 0], hist, [-1, -1], ctx, lh, mtp)
end

function gpu_mtp_new(gm::GPUModel; ctx::Int=gm.ctx)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    km = gm.kv_k_mode; vm = gm.kv_v_mode
    krb = kv_rowbytes(km, c.head_dim) * c.n_head_kv
    vrb = kv_rowbytes(vm, c.head_dim) * c.n_head_kv
    k = Mantle.devicearray(dev, UInt8, (max(1, ctx * krb),))
    v = Mantle.devicearray(dev, UInt8, (max(1, ctx * vrb),))
    pool = gpu_f32_zeros(dev, 1)
    return GPUMtp(GpuAttnState(k, v, pool, 0, km, vm, krb, vrb), 0, Int[], Any[], 0, 0)
end

function gpu_reset_state!(gm::GPUModel, st::GPUState)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    for l in st.layers
        if l isa GpuRecurrentState
            n = length(l.conv); n > 0 && zero_kernel!(dev, 256)(l.conv, n; ndrange = n)
            n = length(l.s); n > 0 && zero_kernel!(dev, 256)(l.s, n; ndrange = n)
        end
        # Attention KV rows at/after pos 0 are overwritten before they are read; QSA pool
        # blocks restart at position 0 (qsa_pool_add sets the element on pos % 4 == 0).
    end
    if c.n_embd_ple > 0
        n = length(st.ple_hist); n > 0 && zero_kernel!(dev, 256)(st.ple_hist, n; ndrange = n)
    end
    if length(st.last_hid) > 1
        n = length(st.last_hid); zero_kernel!(dev, 256)(st.last_hid, n; ndrange = n)
    end
    st.pos = 0
    st.rope_pos = [0, 0, 0, 0]
    st.ple_prev = [-1, -1]
    if st.mtp !== nothing
        ms = st.mtp
        ms.pos = 0
        empty!(ms.pend); empty!(ms.pend_hids)
        ms.adapt_window = 0; ms.adapt_skip = 0
    end
    return st
end

function gpu_tables_args(dev, tabs::GpuTables)
    (tabs.iq1s, tabs.iq2xsg, tabs.iq2xxsg, tabs.iq2sg, tabs.iq3xxsg, tabs.iq3sg,
     tabs.ksigns, tabs.kv4nl, tabs.tqlut)
end

function gpu_matvec(gm::GPUModel, gt::GpuTensor, x)
    dev = gm.ctxgpu.dev
    rows = gt.rows; cols = gt.cols
    out = Mantle.devicearray(dev, Float32, (rows,))
    if gt.f32direct
        # gt.data is a (cols, rows) CuArray(matrix)
        Mantle.gemv!(out, x, gt.data)
        return out
    end
    tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
    # Fast warp-per-row dp4a path with int8 activations for quantized matrices.
    if q8_gemv_supported(gt.ty) && cols % 256 == 0 && (cols >= 1024 || rows >= 2048) && get(ENV, "STRATA_FLOAT_DECODE", "0") != "1"
        qs = get(gm.small, "__q8_q", nothing)
        qs === nothing && (qs = Mantle.devicearray(dev, UInt8, (cols,)); gm.small["__q8_q"] = qs)
        qd = get(gm.small, "__q8_d", nothing)
        qd === nothing && (qd = Mantle.devicearray(dev, Float32, (max(cols ÷ 32, 1),)); gm.small["__q8_d"] = qd)
        if length(qs) < cols
            qs = Mantle.devicearray(dev, UInt8, (cols,)); gm.small["__q8_q"] = qs
        end
        if length(qd) < cols ÷ 32
            qd = Mantle.devicearray(dev, Float32, (cols ÷ 32,)); gm.small["__q8_d"] = qd
        end
        quant_q8_kernel!(dev, 64)(qs, qd, x, cols; ndrange = cld(cols ÷ 32, 256) * 256)
        sbb = (256 ÷ gt.be) * gt.bb
        nblocks = cld(rows, 8)
        q8_gemv_kernel!(dev, 256)(out, gt.data, gt.byteoff, qs, qd, rows, cols,
            gt.bpr * gt.bb, sbb, gt.scale, Val(Int(gt.ty)), Val(Symbol(gm.opts.backend)), tabs...;
            ndrange = nblocks * 256)
        return out
    end
    rpw = gt.bpr <= 32 ? max(1, 32 ÷ gt.bpr) : 1
    ngroups = cld(rows, rpw)
    fused_quant_matvec_kernel!(dev, 32)(out, gt.data, gt.byteoff, x, cols, rows,
        gt.bpr, gt.bb, gt.be, gt.scale, Val(Int(gt.ty)), tabs...;
        ndrange = ngroups * 32)
    return out
end

function gpu_hc_read!(gm::GPUModel, r, prefix::String; with_inject::Bool=true)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    n = c.n_embd; hc = c.hc_n; d = hc * n
    normw = gpu_vec_name(gm, prefix * "norm.weight")
    xn = gpu_f32_zeros(dev, d)
    rms_norm_rows_parallel_kernel!(dev, 128)(xn, r, normw, hc, n, c.eps, hc; ndrange = (hc) * 128)
    down = gpu_matvec(gm, gm.dense[prefix * "down.weight"], xn)
    hc_silu_kernel!(dev, 256)(down, 1.0f0 / hc, length(down); ndrange = length(down))
    up = gpu_matvec(gm, gm.dense[prefix * "up.weight"], down)
    mixed = gpu_f32_zeros(dev, n)
    hc_mix_kernel!(dev, 256)(mixed, xn, up, n, hc; ndrange = n)
    inj = if with_inject && haskey(gm.dense, prefix * "inject.weight")
        gpu_matvec(gm, gm.dense[prefix * "inject.weight"], xn)
    else
        gpu_f32_zeros(dev, 0)
    end
    return mixed, inj
end

function gpu_hc_write!(gm::GPUModel, r, out, inj)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    isempty(inj) && return
    hc_write_kernel!(dev, 256)(r, out, inj, c.n_embd, c.hc_n; ndrange = c.n_embd * c.hc_n)
    return
end

function gpu_ple_layer!(gm::GPUModel, il::Int, r, emb, hist)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    n = c.n_embd; hc = c.hc_n; d = hc * n
    base = "blk.$il."
    key = gpu_matvec(gm, gm.dense[base * "ple_key.weight"], emb)
    value = gpu_matvec(gm, gm.dense[base * "ple_value.weight"], emb)
    kn = gpu_vec_layer(gm, il, "ple_norm_key.weight")
    qn = gpu_vec_layer(gm, il, "ple_norm_query.weight")
    cn = gpu_vec_layer(gm, il, "ple_norm_conv.weight")
    kw = gpu_vec_layer(gm, il, "ple_conv1d.weight")
    key_n = gpu_f32_zeros(dev, d)
    query_n = gpu_f32_zeros(dev, d)
    rms_norm_rows_parallel_kernel!(dev, 128)(key_n, key, kn, hc, n, c.eps, hc; ndrange = (hc) * 128)
    rms_norm_rows_parallel_kernel!(dev, 128)(query_n, r, qn, hc, n, c.eps, hc; ndrange = (hc) * 128)
    gated = gpu_f32_zeros(dev, d)
    ple_gate_parallel_kernel!(dev, 128)(gated, key_n, query_n, value, n, hc; ndrange = hc * 128)
    norm = gpu_f32_zeros(dev, d)
    rms_norm_rows_parallel_kernel!(dev, 128)(norm, gated, cn, hc, n, c.eps, hc; ndrange = (hc) * 128)
    ple_conv_kernel!(dev, 256)(r, gated, norm, kw, hist, d, n, hc; ndrange = d)
    ple_hist_update_kernel!(dev, 256)(hist, norm, d, PLE_HIST; ndrange = d)
    return
end

function gpu_deltanet!(gm::GPUModel, il::Int, h, ls::GpuRecurrentState)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    n = c.n_embd
    dk = c.ssm_d_state; nk = c.ssm_n_group; nv = c.ssm_dt_rank
    dv = ssm_dv(c); channels = c.ssm_d_inner + 2 * nk * dk; kw = c.ssm_conv
    qkv = gpu_matvec(gm, gm.dense[base * "attn_qkv.weight"], h)
    z = gpu_matvec(gm, gm.dense[base * "attn_gate.weight"], h)
    beta_raw = gpu_matvec(gm, gm.dense[base * "ssm_beta.weight"], h)
    alpha_raw = gpu_matvec(gm, gm.dense[base * "ssm_alpha.weight"], h)
    y = gpu_f32_zeros(dev, channels)
    wconv = gpu_vec_layer(gm, il, "ssm_conv1d.weight")
    conv_silu_kernel!(dev, 256)(qkv, ls.conv, wconv, y, channels, kw, 0, c.eps; ndrange = channels)
    l2_norm_heads_kernel!(dev, 256)(y, dk, 2 * nk, c.eps; ndrange = 2 * nk)
    beta_g = gpu_f32_zeros(dev, nv)
    decay_g = gpu_f32_zeros(dev, nv)
    dt_bias = gpu_vec_layer(gm, il, "ssm_dt.bias")
    av = gpu_vec_layer(gm, il, "ssm_a")
    ssm_gates_kernel!(dev, 256)(beta_g, decay_g, beta_raw, alpha_raw, dt_bias, av, nv; ndrange = nv)
    o = gpu_f32_zeros(dev, c.ssm_d_inner)
    scale = 1.0f0 / sqrt(Float32(dk))
    deltanet_update_parallel_kernel!(dev, 128)(o, ls.s, beta_g, decay_g, y, nk, nv, dv, dk, c.k_interleave, scale, 0;
                                       ndrange = nv * dv * 128)
    normw = gpu_vec_layer(gm, il, "ssm_norm.weight")
    out = gpu_f32_zeros(dev, c.ssm_d_inner)
    norm_gate_parallel_kernel!(dev, 128)(out, o, normw, z, dv, nv, c.eps, c.arch == "qwen4exp"; ndrange = nv * 128)
    return gpu_matvec(gm, gm.dense[base * "ssm_out.weight"], out)
end

function gpu_qsa_update!(gm::GPUModel, il::Int, hs::GpuAttnState, h, pos::Int)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    d = c.idx_head_dim
    raw = gpu_matvec(gm, gm.dense[base * "indexer.k_proj.weight"], h)
    qsa_pool_add_kernel!(dev, 256)(hs.pool, raw, pos, d; ndrange = d)
    if mod(pos + 1, QSA_POOL) == 0
        normw = gpu_vec_layer(gm, il, "indexer.k_norm.weight")
        block_start = pos + 1 - QSA_POOL
        qsa_finish_kernel!(dev, 1)(hs.pool, block_start, d, c.n_rot, c.rope_base, c.eps, normw; ndrange = 1)
    end
    return raw
end

function gpu_qsa_select!(gm::GPUModel, il::Int, hs::GpuAttnState, h, pos::Int, rope_pos::Vector{Int})
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    nh = c.idx_n_head; d = c.idx_head_dim
    nb = (pos + 1) ÷ QSA_POOL
    top = c.idx_top_k ÷ QSA_POOL
    qr = gpu_matvec(gm, gm.dense[base * "indexer.q_proj.weight"], h)
    qn = gpu_vec_layer(gm, il, "indexer.q_norm.weight")
    qnorm = gpu_f32_zeros(dev, nh * d)
    rms_norm_strided_parallel_kernel!(dev, 128)(qnorm, qr, 0, d, qn, nh, d, c.eps, 1; ndrange = (nh) * 128)
    if c.mrope_sections !== nothing
        s0, s1, s2, s3 = c.mrope_sections
        rope_heads_mrope_kernel!(dev, 256)(qnorm, d, nh, c.n_rot, c.rope_base,
            rope_pos[1], rope_pos[2], rope_pos[3], rope_pos[4], s0, s1, s2, s3;
            ndrange = (nh, c.n_rot ÷ 2))
    else
        rope_heads_kernel!(dev, 256)(qnorm, d, nh, c.n_rot, c.rope_base, pos, 0; ndrange = (nh, c.n_rot ÷ 2))
    end
    score = gpu_f32_zeros(dev, nb)
    qsa_score_kernel!(dev, 256)(score, qnorm, hs.pool, nh, d, nb; ndrange = nb)
    sh = gpu_to_host(dev, score)
    blocks = InferStrata.top_k(sh, top)
    sort!(blocks)
    cells = Int32[]
    for b in blocks
        for x in (b * QSA_POOL):(b * QSA_POOL + QSA_POOL - 1)
            push!(cells, Int32(x))
        end
    end
    for x in (nb * QSA_POOL):pos
        push!(cells, Int32(x))
    end
    return cells
end

function gpu_attn_cells(gm::GPUModel, il::Int, pos::Int)
    c = gm.m.cfg
    if il < length(c.swa) && c.swa[il + 1]
        return Int32.(collect(max(0, pos + 1 - c.n_swa):pos))
    end
    return Int32.(collect(0:pos))
end

function gpu_kv_write!(gm::GPUModel, hs::GpuAttnState, k, v, pos::Int; k_off::Int=0, v_off::Int=0)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    nkv = c.n_head_kv; hd = c.head_dim
    mk = hs.k_mode; mv = hs.v_mode
    rowpos = hs.window > 0 ? mod(pos, hs.window) : pos
    if mk == 0 || mk == 1
        kv_write_float_one_kernel!(dev, 256)(hs.k, k, rowpos, nkv, hd, mk, k_off; ndrange = nkv * hd)
    elseif mk == 2
        kv_write_q8_kernel!(dev, 256)(hs.k, k, rowpos, nkv, hd, nkv * (hd ÷ 32), k_off; ndrange = nkv * (hd ÷ 32))
    elseif mk == 3
        kv_write_q4_kernel!(dev, 256)(hs.k, k, rowpos, nkv, hd, nkv * (hd ÷ 32), k_off; ndrange = nkv * (hd ÷ 32))
    elseif mk == 4
        kv_write_q5_kernel!(dev, 256)(hs.k, k, rowpos, nkv, hd, nkv * (hd ÷ 32), k_off; ndrange = nkv * (hd ÷ 32))
    elseif mk == 5
        kv_write_q2_kernel!(dev, 256)(hs.k, k, rowpos, nkv, hd, nkv * (hd ÷ 32), k_off; ndrange = nkv * (hd ÷ 32))
    end
    if mv == 0 || mv == 1
        kv_write_float_one_kernel!(dev, 256)(hs.v, v, rowpos, nkv, hd, mv, v_off; ndrange = nkv * hd)
    elseif mv == 2
        kv_write_q8_kernel!(dev, 256)(hs.v, v, rowpos, nkv, hd, nkv * (hd ÷ 32), v_off; ndrange = nkv * (hd ÷ 32))
    elseif mv == 3
        kv_write_q4_kernel!(dev, 256)(hs.v, v, rowpos, nkv, hd, nkv * (hd ÷ 32), v_off; ndrange = nkv * (hd ÷ 32))
    elseif mv == 4
        kv_write_q5_kernel!(dev, 256)(hs.v, v, rowpos, nkv, hd, nkv * (hd ÷ 32), v_off; ndrange = nkv * (hd ÷ 32))
    elseif mv == 5
        kv_write_q2_kernel!(dev, 256)(hs.v, v, rowpos, nkv, hd, nkv * (hd ÷ 32), v_off; ndrange = nkv * (hd ÷ 32))
    end
    return
end

function gpu_attention!(gm::GPUModel, il::Int, h, hs::GpuAttnState, pos::Int, rope_pos::Vector{Int})
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    nh = c.n_head; nkv = c.n_head_kv; hd = c.head_dim
    qs = c.q_gate ? 2 * hd : hd
    qsa_active = c.idx_top_k > 0 && il < c.n_layer && has_layer_tensor(gm.m.w, il, "indexer.k_proj.weight")
    cells = nothing
    if qsa_active
        gpu_qsa_update!(gm, il, hs, h, pos)
        if (pos + 1) ÷ QSA_POOL > c.idx_top_k ÷ QSA_POOL
            cells = gpu_qsa_select!(gm, il, hs, h, pos, rope_pos)
        end
    end
    cells === nothing && (cells = gpu_attn_cells(gm, il, pos))
    qg = gpu_matvec(gm, gm.dense[base * "attn_q.weight"], h)
    kraw = gpu_matvec(gm, gm.dense[base * "attn_k.weight"], h)
    v = gpu_matvec(gm, gm.dense[base * "attn_v.weight"], h)
    qn = gpu_vec_layer(gm, il, "attn_q_norm.weight")
    kn = gpu_vec_layer(gm, il, "attn_k_norm.weight")
    q = gpu_f32_zeros(dev, nh * hd)
    k = gpu_f32_zeros(dev, nkv * hd)
    rms_norm_strided_parallel_kernel!(dev, 128)(q, qg, 0, qs, qn, nh, hd, c.eps, 1; ndrange = (nh) * 128)
    rms_norm_strided_parallel_kernel!(dev, 128)(k, kraw, 0, hd, kn, nkv, hd, c.eps, 1; ndrange = (nkv) * 128)
    use_rope = il < length(c.rope_layer) ? c.rope_layer[il + 1] : true
    if use_rope
        if c.mrope_sections !== nothing
            s0, s1, s2, s3 = c.mrope_sections
            rope_heads_mrope_kernel!(dev, 256)(q, hd, nh, c.n_rot, c.rope_base,
                rope_pos[1], rope_pos[2], rope_pos[3], rope_pos[4], s0, s1, s2, s3;
                ndrange = (nh, c.n_rot ÷ 2))
            rope_heads_mrope_kernel!(dev, 256)(k, hd, nkv, c.n_rot, c.rope_base,
                rope_pos[1], rope_pos[2], rope_pos[3], rope_pos[4], s0, s1, s2, s3;
                ndrange = (nkv, c.n_rot ÷ 2))
        else
            rope_heads_kernel!(dev, 256)(q, hd, nh, c.n_rot, c.rope_base, pos, 0; ndrange = (nh, c.n_rot ÷ 2))
            rope_heads_kernel!(dev, 256)(k, hd, nkv, c.n_rot, c.rope_base, pos, 0; ndrange = (nkv, c.n_rot ÷ 2))
        end
    end
    gpu_kv_write!(gm, hs, k, v, pos)
    cells_gpu = Mantle.devicearray(dev, cells)
    ncells = length(cells)
    out = gpu_f32_zeros(dev, nh * hd)
    scales = 1.0f0 / sqrt(Float32(hd))
    sink = c.attn_sinks ? gpu_vec_layer(gm, il, "attn_sinks.weight") : gm.dummy1
    has_sink = c.attn_sinks
    qgate_arg = c.q_gate ? qg : gm.dummy1
    attention_decode_block_kernel!(dev, 256)(out, q, hs.k, hs.v, cells_gpu, ncells, nh, nkv, hd, scales,
        hs.window, Val(hs.k_mode), Val(hs.v_mode), Val(Symbol(gm.opts.backend)), sink, has_sink,
        qgate_arg, c.q_gate, 0, 0; ndrange = nh * 256)
    return gpu_matvec(gm, gm.dense[base * "attn_output.weight"], out)
end

function gpu_dense_ffn!(gm::GPUModel, il::Int, h)
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    gate = gpu_matvec(gm, gm.dense[base * "ffn_gate.weight"], h)
    up = gpu_matvec(gm, gm.dense[base * "ffn_up.weight"], h)
    silu_mul_kernel!(dev, 256)(gate, up, length(gate); ndrange = length(gate))
    return gpu_matvec(gm, gm.dense[base * "ffn_down.weight"], gate)
end

function copy_tensor_to_buf!(gm::GPUModel, t::Tensor, buf, off::Int)
    nb = tensor_nbytes(t)
    nb == 0 && return
    madvise_tensor!(t; advice=3)
    host = unsafe_wrap(Array, tensor_ptr(t), nb; own=false)
    Mantle.adopt!(gm.ctxgpu.dev)
    copyto!(buf, off + 1, host, 1, nb)
    return
end

function expert_tensors_in_buf(gm::GPUModel, il::Int, e::Int, buf, base::Int)
    c = gm.m.cfg
    ne = max(c.n_expert, 1)
    w = gm.m.w
    function wrap(name, off)
        has_layer_tensor(w, il, name) || return nothing
        t = tensor_expert(layer_tensor(w, il, name), e, ne)
        mb = gpu_bytes_meta(t)
        mb === nothing && return nothing
        be, bb, bpr, nb = mb
        return GpuTensor(t.ty, t.cols, t.rows, t.scale, buf, false, be, bb, bpr, nb, base + off)
    end
    l = il + 1
    offu = l <= length(gm.expert_layer_off_up) ? gm.expert_layer_off_up[l] : gm.expert_off_up
    offd = l <= length(gm.expert_layer_off_down) ? gm.expert_layer_off_down[l] : gm.expert_off_down
    gt = wrap("ffn_gate_exps.weight", 0)
    ut = wrap("ffn_up_exps.weight", offu)
    dt = wrap("ffn_down_exps.weight", offd)
    (gt === nothing || ut === nothing || dt === nothing) && return nothing
    return (gt, ut, dt)
end

function copy_expert_to_slot!(gm::GPUModel, il::Int, e::Int, slot::Int)
    gm.expert_stride > 0 && gm.expert_pool !== nothing || return
    c = gm.m.cfg; ne = max(c.n_expert, 1); w = gm.m.w
    base = gm.expert_slot_base[slot]
    l = il + 1
    offu = gm.expert_layer_off_up[l]; offd = gm.expert_layer_off_down[l]
    has_layer_tensor(w, il, "ffn_gate_exps.weight") || return
    tg = tensor_expert(layer_tensor(w, il, "ffn_gate_exps.weight"), e, ne)
    tu = tensor_expert(layer_tensor(w, il, "ffn_up_exps.weight"), e, ne)
    td = tensor_expert(layer_tensor(w, il, "ffn_down_exps.weight"), e, ne)
    (tensor_nbytes(tg) <= gm.expert_max_gate && tensor_nbytes(tu) <= gm.expert_max_up &&
     tensor_nbytes(td) <= gm.expert_max_down) || return
    copy_tensor_to_buf!(gm, tg, gm.expert_pool, base)
    copy_tensor_to_buf!(gm, tu, gm.expert_pool, base + offu)
    copy_tensor_to_buf!(gm, td, gm.expert_pool, base + offd)
    return
end

function resident_expert_tensors(gm::GPUModel, il::Int, e::Int)
    slot = get(gm.expert_owner_slot, (il, e), 0)
    slot == 0 && return nothing
    return expert_tensors_in_buf(gm, il, e, gm.expert_pool, gm.expert_slot_base[slot])
end

function stage_expert_tensors!(gm::GPUModel, il::Int, e::Int)
    gm.expert_stage_n > 0 || return nothing
    st = mod(gm.expert_stage_next - 1, gm.expert_stage_n) + 1
    gm.expert_stage_next = st + 1
    base = (st - 1) * gm.expert_stride
    c = gm.m.cfg; ne = max(c.n_expert, 1); w = gm.m.w
    tg = tensor_expert(layer_tensor(w, il, "ffn_gate_exps.weight"), e, ne)
    tu = tensor_expert(layer_tensor(w, il, "ffn_up_exps.weight"), e, ne)
    td = tensor_expert(layer_tensor(w, il, "ffn_down_exps.weight"), e, ne)
    (tensor_nbytes(tg) <= gm.expert_max_gate && tensor_nbytes(tu) <= gm.expert_max_up &&
     tensor_nbytes(td) <= gm.expert_max_down) || return nothing
    l = il + 1
    copy_tensor_to_buf!(gm, tg, gm.expert_stage, base)
    copy_tensor_to_buf!(gm, tu, gm.expert_stage, base + gm.expert_layer_off_up[l])
    copy_tensor_to_buf!(gm, td, gm.expert_stage, base + gm.expert_layer_off_down[l])
    return expert_tensors_in_buf(gm, il, e, gm.expert_stage, base)
end

function stage_expert_group!(gm::GPUModel, il::Int, experts::Vector{Int})
    gm.expert_stage_n > 0 || return nothing
    c = gm.m.cfg; ne = max(c.n_expert, 1); w = gm.m.w
    ns = length(experts)
    ns <= gm.expert_stage_n || error("stage group larger than stage slots")
    total = ns * gm.expert_stride
    host = get(gm.batch_cache, :stage_host, nothing)
    if host === nothing || length(host) < total
        host = Vector{UInt8}(undef, total)
        gm.batch_cache[:stage_host] = host
    end
    # Gather the already-prefetched tensors into one contiguous host buffer.
    l = il + 1
    offu = gm.expert_layer_off_up[l]; offd = gm.expert_layer_off_down[l]
    for (si, e) in enumerate(experts)
        base = (si - 1) * gm.expert_stride
        for (name, off) in (("ffn_gate_exps.weight", 0), ("ffn_up_exps.weight", offu),
                            ("ffn_down_exps.weight", offd))
            has_layer_tensor(w, il, name) || continue
            t = tensor_expert(layer_tensor(w, il, name), e, ne)
            nb = tensor_nbytes(t)
            nb == 0 && continue
            dst = Ptr{UInt8}(pointer(host) + base + off)
            src = Ptr{UInt8}(tensor_ptr(t))
            GC.@preserve host unsafe_copyto!(dst, src, nb)
        end
    end
    copyto!(gm.expert_stage, 1, host, 1, total)
    tups = Vector{Any}(undef, ns)
    for (si, e) in enumerate(experts)
        tups[si] = expert_tensors_in_buf(gm, il, e, gm.expert_stage, (si - 1) * gm.expert_stride)
    end
    return tups
end

function expert_contribution!(gm::GPUModel, tup, h, wt::Float32, y_gpu)
    dev = gm.ctxgpu.dev
    gt, ut, dt_ = tup
    g = gpu_matvec(gm, gt, h)
    u = gpu_matvec(gm, ut, h)
    silu_mul_kernel!(dev, 256)(g, u, length(g); ndrange = length(g))
    dg = gpu_matvec(gm, dt_, g)
    saxpy_kernel!(dev, 256)(y_gpu, dg, wt, length(y_gpu); ndrange = length(y_gpu))
    return
end

function record_route!(gm::GPUModel, il::Int, ids)
    c = gm.m.cfg
    ne = max(c.n_expert, 1)
    il >= 0 || return
    base = il * ne
    for e in ids
        i = base + Int(e) + 1
        i <= length(gm.expert_counts) || continue
        if gm.in_prefill
            gm.expert_prompt[i] += 1.0f0
        else
            gm.expert_counts[i] += 1.0f0
            gm.expert_long[i] += 1.0f0
            gm.expert_recorded = true
        end
    end
    return
end

function expert_swap!(gm::GPUModel, max_swaps::Int; decay::Bool=false)
    (gm.expert_fixed || gm.expert_nslots == 0) && return 0
    c = gm.m.cfg
    ne = max(c.n_expert, 1)
    if decay
        for i in eachindex(gm.expert_counts)
            gm.expert_counts[i] *= 0.95f0
            gm.expert_long[i] *= 0.999f0
        end
    end
    Base.invokelatest(backend_synchronize, gm.ctxgpu.ops)
    nswap = 0
    cnt_slot(s) = (o = gm.expert_owner[s]; o === nothing ? -Inf32 : gm.expert_counts[o[1] * ne + o[2] + 1])
    for il in 0:(length(gm.expert_layer_slots) - 1)
        is_moe_layer(c, il) && has_layer_tensor(gm.m.w, il, "ffn_gate_exps.weight") || continue
        hot = Tuple{Float32,Int}[]
        for e in 0:(ne - 1)
            haskey(gm.expert_owner_slot, (il, e)) && continue
            push!(hot, (gm.expert_counts[il * ne + e + 1], e))
        end
        isempty(hot) && continue
        sort!(hot; by = x -> (-x[1], x[2]))
        slots = copy(gm.expert_layer_slots[il + 1])
        isempty(slots) && continue
        sort!(slots; by = s -> (cnt_slot(s), s))
        for (i, slot) in enumerate(slots)
            nswap >= max_swaps && break
            i > length(hot) && break
            hc, he = hot[i]
            old = gm.expert_owner[slot]
            oldc = old === nothing ? -Inf32 : cnt_slot(slot)
            if old !== nothing && hc < 1.5f0 * oldc + 2.0f0
                break
            end
            old === nothing || delete!(gm.expert_owner_slot, old)
            gm.expert_owner[slot] = (il, he)
            gm.expert_owner_slot[(il, he)] = slot
            copy_expert_to_slot!(gm, il, he, slot)
            nswap += 1
            gm.expert_swaps += 1
        end
        nswap >= max_swaps && break
    end
    nswap > 0 && sync_expert_table!(gm)
    return nswap
end

function sync_expert_table!(gm::GPUModel)
    ne = max(gm.m.cfg.n_expert, 1)
    fill!(gm.expert_table_host, Int32(0))
    for (slot, o) in enumerate(gm.expert_owner)
        o === nothing && continue
        il, e = o
        idx = il * ne + e + 1
        l = il + 1
        first_slot = l <= length(gm.expert_layer_slots) && !isempty(gm.expert_layer_slots[l]) ? first(gm.expert_layer_slots[l]) : slot
        idx <= length(gm.expert_table_host) && (gm.expert_table_host[idx] = Int32(slot - first_slot + 1))
    end
    copyto!(gm.expert_table_dev, gm.expert_table_host)
    return
end

function expert_adapt!(gm::GPUModel)
    expert_swap!(gm, gm.expert_adapt_swaps; decay=true)
end

function expert_settle_prompt!(gm::GPUModel)
    (gm.expert_fixed || gm.expert_profile === nothing) && (fill!(gm.expert_prompt, 0.0f0); return 0)
    c = gm.m.cfg
    ne = max(c.n_expert, 1)
    n_layers = c.n_layer + (gm.has_mtp ? 1 : 0)
    for il in 0:(n_layers - 1)
        r = (il * ne + 1):((il + 1) * ne)
        for i in r
            gm.expert_counts[i] += gm.expert_prompt[i]
        end
        s = sum(view(gm.expert_counts, r))
        if s > gm.expert_steady && s > 0
            sc = gm.expert_steady / s
            for i in r
                gm.expert_counts[i] *= sc
            end
        end
    end
    fill!(gm.expert_prompt, 0.0f0)
    return expert_swap!(gm, gm.expert_nslots; decay=false)
end

function save_expert_profile!(gm::GPUModel)
    gm.expert_profile === nothing && return false
    gm.expert_recorded || return false
    try
        d = dirname(gm.expert_profile)
        mkpath(d)
        tmp = gm.expert_profile * "." * string(getpid()) * ".tmp"
        open(tmp, "w") do io
            write(io, reinterpret(UInt8, gm.expert_long))
        end
        mv(tmp, gm.expert_profile; force=true)
        return true
    catch
        return false
    end
end

function pin_worker_thread!(gm::GPUModel)
    gm.opts.pin || return
    pin_thread_to_core!(1 + (Threads.threadid() - 1))
    return
end

function cpu_expert_tasks(gm::GPUModel, il::Int, h_host::Vector{Float32}, routes)
    n = gm.m.cfg.n_embd
    isempty(routes) && return (Task[], Vector{Vector{Float32}}())
    outs = Vector{Vector{Float32}}(undef, length(routes))
    tasks = Vector{Task}(undef, length(routes))
    for i in eachindex(routes)
        e, wt = routes[i]
        tasks[i] = Threads.@spawn begin
            pin_worker_thread!(gm)
            project_expert(gm.m, il, Int(e), h_host)
        end
    end
    return tasks, outs
end

function finish_cpu_expert_tasks!(gm::GPUModel, il::Int, routes, tasks, outs; y_gpu=nothing)
    n = gm.m.cfg.n_embd
    isempty(routes) && return zeros(Float32, n)
    for i in eachindex(tasks)
        outs[i] = fetch(tasks[i])
    end
    acc = zeros(Float32, n)
    for (i, (e, wt)) in enumerate(routes)
        o = outs[i]
        @inbounds @simd for j in 1:n
            acc[j] += wt * o[j]
        end
    end
    if y_gpu !== nothing
        addg = gpu_f32_from(gm.ctxgpu.dev, acc)
        add_inplace_kernel!(gm.ctxgpu.dev, 256)(y_gpu, addg, n; ndrange = n)
    end
    return acc
end

function madvise_tensor!(t::Tensor; advice::Int=3)
    @static if Sys.islinux()
        try
            t.raw !== nothing && return
            nb = tensor_nbytes(t)
            nb == 0 && return
            p = UInt(tensor_ptr(t))
            page = UInt(4096)
            start = p & ~(page - UInt(1))
            endp = p + UInt(nb)
            a = start
            while a < endp
                l = min(endp - a, UInt(128 << 10))
                ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), Ptr{Cvoid}(a), Csize_t(l), Cint(advice))
                a += l
            end
        catch
        end
    end
    return
end

function cpu_moe_forward!(gm::GPUModel, il::Int, h_host::Vector{Float32},
                           routes::Vector{Tuple{Int,Int,Float32}}, T::Int)
    c = gm.m.cfg
    n = c.n_embd
    acc = zeros(Float32, n * T)
    isempty(routes) && return acc
    ne = max(c.n_expert, 1)
    w = gm.m.w
    e0 = routes[1][1]
    tg0 = tensor_expert(layer_tensor(w, il, "ffn_gate_exps.weight"), e0, ne)
    tu0 = tensor_expert(layer_tensor(w, il, "ffn_up_exps.weight"), e0, ne)
    td0 = tensor_expert(layer_tensor(w, il, "ffn_down_exps.weight"), e0, ne)
    rows_g = tg0.rows; cols = tg0.cols; rows_d = td0.rows
    uniform = tg0.ty == tu0.ty && td0.cols == rows_g && td0.rows == n && rows_d == n
    if uniform
        for (e, tok, wt) in routes
            tg = tensor_expert(layer_tensor(w, il, "ffn_gate_exps.weight"), e, ne)
            tu = tensor_expert(layer_tensor(w, il, "ffn_up_exps.weight"), e, ne)
            td = tensor_expert(layer_tensor(w, il, "ffn_down_exps.weight"), e, ne)
            if tg.ty != tg0.ty || tu.ty != tu0.ty || td.ty != td0.ty ||
               tg.rows != rows_g || tg.cols != cols || td.rows != n || td.cols != rows_g
                uniform = false
                break
            end
        end
    end
    if !uniform
        # Rare mixed-quant layer: compute via per-tensor KA CPU matvec.
        for (e, tok, wt) in routes
            hcol = Vector{Float32}(h_host[(tok * n + 1):((tok + 1) * n)])
            o = project_expert(gm.m, il, e, hcol)
            @inbounds @simd for j in 1:n
                acc[tok * n + j] += wt * o[j]
            end
        end
        return acc
    end
    floatty = (ty) -> ty in (F32, F16, BF16, F8E4M3)
    if q8_gemv_supported(tg0.ty) && q8_gemv_supported(td0.ty) && cols % 256 == 0 && rows_g % 256 == 0
        m = length(routes)
        gptrs = Vector{Ptr{UInt8}}(undef, m)
        uptrs = Vector{Ptr{UInt8}}(undef, m)
        dptrs = Vector{Ptr{UInt8}}(undef, m)
        tokidx = Vector{Int32}(undef, m)
        for r in 1:m
            e, tok, wt = routes[r]
            tg = tensor_expert(layer_tensor(w, il, "ffn_gate_exps.weight"), e, ne)
            tu = tensor_expert(layer_tensor(w, il, "ffn_up_exps.weight"), e, ne)
            td = tensor_expert(layer_tensor(w, il, "ffn_down_exps.weight"), e, ne)
            madvise_tensor!(tg); madvise_tensor!(tu); madvise_tensor!(td)
            gptrs[r] = Ptr{UInt8}(tensor_ptr(tg))
            uptrs[r] = Ptr{UInt8}(tensor_ptr(tu))
            dptrs[r] = Ptr{UInt8}(tensor_ptr(td))
            tokidx[r] = Int32(tok)
        end
        nd = n ÷ 32
        qs_h = Vector{UInt32}(undef, (n ÷ 4) * T)
        qd_h = Vector{Float32}(undef, nd * T)
        native_quant_q8_rows_packed!(qs_h, qd_h, h_host, n, T)
        act = Vector{Float32}(undef, m * rows_g)
        tabs = CPU_LUT_TABLES
        tg0ty = tg0.ty; td0ty = td0.ty
        rb_g = cols ÷ block_elems_launch(Int(tg0ty)) * block_bytes_launch(Int(tg0ty))
        vn = cpu_has_avx_vnni()
        native_moe_gateup!(act, gptrs, uptrs, qs_h, qd_h, tokidx,
            rows_g, cols, rb_g, nd, tg0.scale, Val(Int(tg0ty)), Val(vn), tabs...)
        nda = rows_g ÷ 32
        qs_a = Vector{UInt32}(undef, (rows_g ÷ 4) * m)
        qd_a = Vector{Float32}(undef, m * nda)
        native_quant_q8_rows_packed!(qs_a, qd_a, act, rows_g, m)
        yroute = Vector{Float32}(undef, m * n)
        rb_d = rows_g ÷ block_elems_launch(Int(td0ty)) * block_bytes_launch(Int(td0ty))
        native_moe_down!(yroute, dptrs, qs_a, qd_a,
            n, rows_g, rb_d, nda, td0.scale, Val(Int(td0ty)), Val(vn), tabs...)
        for r in 1:m
            e, tok, wt = routes[r]
            @inbounds @simd for row in 1:n
                acc[tok * n + row] += wt * yroute[(r - 1) * n + row]
            end
        end
        return acc
    end
    be_g = floatty(tg0.ty) ? 32 : block_elems(tg0.ty)
    bb_g = floatty(tg0.ty) ? block_bytes(tg0.ty) * 32 : block_bytes(tg0.ty)
    bpr_g = cols ÷ be_g
    be_d = floatty(td0.ty) ? 32 : block_elems(td0.ty)
    bb_d = floatty(td0.ty) ? block_bytes(td0.ty) * 32 : block_bytes(td0.ty)
    bpr_d = rows_g ÷ be_d
    m = length(routes)
    gptrs = Vector{Ptr{UInt8}}(undef, m)
    uptrs = Vector{Ptr{UInt8}}(undef, m)
    dptrs = Vector{Ptr{UInt8}}(undef, m)
    tokidx = Vector{Int32}(undef, m)
    act = Vector{Float32}(undef, m * rows_g)
    yroute = Vector{Float32}(undef, m * n)
    for r in 1:m
        e, tok, wt = routes[r]
        tg = tensor_expert(layer_tensor(w, il, "ffn_gate_exps.weight"), e, ne)
        tu = tensor_expert(layer_tensor(w, il, "ffn_up_exps.weight"), e, ne)
        td = tensor_expert(layer_tensor(w, il, "ffn_down_exps.weight"), e, ne)
        madvise_tensor!(tg); madvise_tensor!(tu); madvise_tensor!(td)
        gptrs[r] = Ptr{UInt8}(tensor_ptr(tg))
        uptrs[r] = Ptr{UInt8}(tensor_ptr(tu))
        dptrs[r] = Ptr{UInt8}(tensor_ptr(td))
        tokidx[r] = Int32(tok)
    end
    harness_tabs = CPU_LUT_TABLES
    cpu_moe_gateup_kernel!(KA_CPU, 64)(act, gptrs, uptrs, h_host, tokidx, rows_g, cols, bpr_g,
        bb_g, be_g, tg0.scale, Val(Int(tg0.ty)), harness_tabs...;
        ndrange = m * rows_g)
    cpu_moe_down_kernel!(KA_CPU, 64)(yroute, dptrs, act, n, rows_g, bpr_d, bb_d, be_d,
        td0.scale, Val(Int(td0.ty)), harness_tabs...; ndrange = m * n)
    for r in 1:m
        e, tok, wt = routes[r]
        @inbounds @simd for row in 1:n
            acc[tok * n + row] += wt * yroute[(r - 1) * n + row]
        end
    end

    return acc
end

function gpu_moe!(gm::GPUModel, il::Int, h)
    if !gm.in_prefill
        r = gpu_moe_fast_decode!(gm, il, h, 1)
        r === nothing || return r
    end
    dbg = get(ENV, "STRATA_PROF_MOE", "") == "1"
    tdbg = dbg ? time() : 0.0
    dbglog = String[]
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    n = c.n_embd
    router = gm.dense[base * "ffn_gate_inp.weight"]
    logits_gpu = gpu_matvec(gm, router, h)
    p = gpu_to_host_pinned(gm, logits_gpu, :moe_router)
    c.router_sigmoid ? (p .= sigmoid.(p)) : softmax!(p)
    k = c.n_expert_used
    top = InferStrata.top_k(p, k)
    sump = max(sum((p[e + 1] for e in top); init = 0.0f0), 6.103515625f-5)
    scale = 1.0f0 / sump * (c.expert_weights_scale == 0 ? 1.0f0 : c.expert_weights_scale)
    route = [(e, p[e + 1] * scale) for e in top]
    record_route!(gm, il, top)
    y_gpu = gpu_f32_zeros(dev, n)
    resident = Tuple{Int,Float32}[]
    staged = Tuple{Int,Float32}[]
    cpu_routes = Tuple{Int,Float32}[]
    misses = Tuple{Int,Float32}[]
    for (ri, (e, wt)) in enumerate(route)
        if haskey(gm.expert_owner_slot, (il, e))
            gm.expert_hits += 1
            push!(resident, (e, Float32(wt)))
        else
            gm.expert_misses += 1
            push!(misses, (e, Float32(wt)))
        end
    end
    if !gm.in_prefill
        # decode: CPU experts run asynchronously while resident GPU experts and the shared expert compute.
        tail_rank = gm.opts.tail_skip
        stage_misses = (get(ENV, "STRATA_STAGE_DECODE", "0") == "1" || gm.opts.host_share > 0) && gm.expert_stage_n > 0
        for (mi, (e, wt)) in enumerate(misses)
            rank = findfirst(r -> r[1] == e, route) - 1
            if tail_rank > 0 && rank >= tail_rank
                gm.expert_tail_picks += 1
                gm.expert_tail_dropped += 1
                continue
            end
            if tail_rank > 0
                gm.expert_tail_picks += 1
            end
            if stage_misses
                push!(staged, (e, wt))
            else
                push!(cpu_routes, (e, wt))
            end
        end
    else
        # prefill: missing experts are staged to GPU unless --prefill-cpu splits a share onto CPU.
        cpu_enabled = gm.opts.prefill_cpu && gm.opts.cpu_frac != 0.0
        frac = gm.opts.cpu_frac >= 0 ? gm.opts.cpu_frac : gm.expert_cpu_frac
        ncpu = if cpu_enabled
            clamp(round(Int, length(misses) * frac), 0, length(misses))
        elseif gm.expert_stage_n == 0
            length(misses)
        else
            0
        end
        if cpu_enabled && ncpu < length(misses) && gm.opts.cpu_frac < 0 && gm.expert_cpu_unsampled >= 7 && ncpu == 0
            ncpu = 1
        end
        if cpu_enabled && gm.opts.cpu_frac < 0
            gm.expert_cpu_unsampled += 1
        end
        ngpu = length(misses) - ncpu
        for (mi, (e, wt)) in enumerate(misses)
            if mi <= ngpu && gm.expert_stage_n > 0
                push!(staged, (e, wt))
            else
                push!(cpu_routes, (e, wt))
            end
        end
    end
    dbg && push!(dbglog, "route=$(round((time()-tdbg)*1e3,digits=2))")
    # CPU activation needed for CPU routes (router sync already drained prior GPU work).
    h_host = isempty(cpu_routes) ? Float32[] : gpu_to_host_pinned(gm, h, :moe_h)
    dbg && push!(dbglog, "hhost=$(round((time()-tdbg)*1e3,digits=2))")
    # GPU resident experts (async enqueue)
    for (e, wt) in resident
        tup = resident_expert_tensors(gm, il, e)
        tup === nothing && continue
        expert_contribution!(gm, tup, h, wt, y_gpu)
    end
    # GPU staged missing experts (prefill default, host-share, or no CPU slots)
    for (e, wt) in staged
        tup = stage_expert_tensors!(gm, il, e)
        if tup === nothing
            # stage unavailable/failed: fall back to CPU for this expert
            push!(cpu_routes, (e, wt))
            continue
        end
        expert_contribution!(gm, tup, h, wt, y_gpu)
    end
    # Shared expert (enqueued before waiting for CPU tasks so CPU/GPU overlap)
    if has_layer_tensor(gm.m.w, il, "ffn_up_shexp.weight")
        g = gpu_matvec(gm, gm.dense[base * "ffn_gate_shexp.weight"], h)
        u = gpu_matvec(gm, gm.dense[base * "ffn_up_shexp.weight"], h)
        silu_mul_kernel!(dev, 256)(g, u, length(g); ndrange = length(g))
        dg = gpu_matvec(gm, gm.dense[base * "ffn_down_shexp.weight"], g)
        if has_layer_tensor(gm.m.w, il, "ffn_gate_inp_shexp.weight")
            gate_gpu = gpu_matvec(gm, gm.dense[base * "ffn_gate_inp_shexp.weight"], h)
            sigmoid_saxpy_kernel!(dev, 256)(y_gpu, dg, gate_gpu, n; ndrange = n)
        else
            saxpy_kernel!(dev, 256)(y_gpu, dg, 1.0f0, n; ndrange = n)
        end
    end
    dbg && push!(dbglog, "gpu=$(round((time()-tdbg)*1e3,digits=2))")
    if !isempty(cpu_routes)
        if isempty(h_host)
            h_host = gpu_to_host_pinned(gm, h, :moe_h)
        end
        t0 = time()
        h_layout = gm.in_prefill ? h_host : copy(h_host)
        # Routes for token-major single-token path always have token index 0.
        rt = Tuple{Int,Int,Float32}[(e, 0, wt) for (e, wt) in cpu_routes]
        acc = cpu_moe_forward!(gm, il, h_layout, rt, 1)
        addg = gpu_upload_async!(gm, :moe_cpu_host, :moe_cpu_dev, acc)
        add_inplace_kernel!(dev, 256)(y_gpu, addg, n; ndrange = n)

        dbg && push!(dbglog, "cpu=$(round((time()-t0)*1e3,digits=2))")
    end
    dbg && println(stderr, "moe il=$il res=", length(resident), " stage=", length(staged), " cpu=", length(cpu_routes), " ", join(dbglog, " "))
    return y_gpu
end

function gpu_step_embed_h!(gm::GPUModel, st::GPUState, x_host::Vector{Float32}, rope_pos::Vector{Int}, token::Int; prefill::Bool=false, shortlist::Bool=false)
    st.pos < gm.ctx || error("context full: $(st.pos) tokens in cache, --ctx $(gm.ctx)")
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    gm.in_prefill = prefill
    hc = c.hc_n
    r_host = repeat(x_host, hc)
    r = gpu_f32_from(dev, r_host)
    emb = if c.n_embd_ple > 0
        eh = ple_embed(gm.m, st.ple_prev, token)
        gpu_f32_from(dev, eh)
    else
        gpu_f32_zeros(dev, 0)
    end
    for il in 0:(c.n_layer - 1)
        if has_layer_tensor(gm.m.w, il, "ple_key.weight")
            gpu_ple_layer!(gm, il, r, emb, st.ple_hist)
        end
        h, inj = gpu_hc_read!(gm, r, "blk.$il.hc_attn_")
        ls = st.layers[il + 1]
        mix = if ls isa GpuRecurrentState
            gpu_deltanet!(gm, il, h, ls)
        else
            gpu_attention!(gm, il, h, ls, st.pos, rope_pos)
        end
        gpu_hc_write!(gm, r, mix, inj)
        h, inj = gpu_hc_read!(gm, r, "blk.$il.hc_ffn_")
        ffn = is_moe_layer(c, il) ? gpu_moe!(gm, il, h) : gpu_dense_ffn!(gm, il, h)
        gpu_hc_write!(gm, r, ffn, inj)
    end
    st.pos += 1
    st.rope_pos = [rope_pos[1] + 1, rope_pos[1] + 1, rope_pos[1] + 1, rope_pos[1] + 1]
    h, _ = gpu_hc_read!(gm, r, "output_hc_"; with_inject=false)
    headname = has_tensor(gm.m.w, "output.weight") ? "output.weight" : "token_embd.weight"
    st.last_hid = r
    logits = gpu_head_logits(gm, gm.dense[headname], h; shortlist=shortlist)
    if !prefill
        gm.expert_tokens += 1
        if gm.expert_tokens % gm.expert_adapt_every == 0
            expert_adapt!(gm)
        end
    end
    return logits, r
end

function gpu_mtp_step!(gm::GPUModel, ms::GPUMtp, hid, token::Int; head::Bool=true, shortlist::Bool=false)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    il = c.n_layer
    n = c.n_embd; hc = c.hc_n
    e = embed(gm.m, token)
    enorm = gpu_vec_layer(gm, il, "nextn.enorm.weight")
    e_gpu = gpu_f32_from(dev, e)
    hn_gpu = gpu_f32_zeros(dev, hc * n)
    hnormw = gpu_vec_layer(gm, il, "nextn.hnorm.weight")
    eg_norm = gpu_f32_zeros(dev, n)
    rms_norm_rows_parallel_kernel!(dev, 128)(eg_norm, e_gpu, enorm, 1, n, c.eps, 1; ndrange = (1) * 128)
    rms_norm_rows_parallel_kernel!(dev, 128)(hn_gpu, hid, hnormw, hc, n, c.eps, hc; ndrange = (hc) * 128)
    proj = gm.dense["blk.$il.nextn.eh_proj.weight"]
    X_eh = gpu_f32_zeros(dev, hc * 2 * n)
    mtp_pack_eh_kernel!(dev, 256)(X_eh, eg_norm, hn_gpu, n, hc, 1;
        ndrange = cld(hc * 2 * n, 256) * 256)
    r = gpu_matmul_new(gm, proj, X_eh, hc)
    h, inj = gpu_hc_read!(gm, r, "blk.$il.hc_attn_")
    mix = gpu_attention!(gm, il, h, ms.kv, ms.pos, [ms.pos, ms.pos, ms.pos, ms.pos])
    gpu_hc_write!(gm, r, mix, inj)
    h, inj = gpu_hc_read!(gm, r, "blk.$il.hc_ffn_")
    ffn = gpu_moe!(gm, il, h)
    gpu_hc_write!(gm, r, ffn, inj)
    ms.pos += 1
    logits = Float32[]
    if head
        h, _ = gpu_hc_read!(gm, r, "blk.$il.nextn.hc_head_"; with_inject=false)
        logits = gpu_head_logits(gm, gm.dense["output.weight"], h; shortlist=shortlist)
    end
    return logits, r
end

function gpu_step!(gm::GPUModel, st::GPUState, token::Integer; prefill::Bool=false, shortlist::Bool=false)
    rope_pos = copy(st.rope_pos)
    x = embed(gm.m, token)
    return gpu_step_embed_h!(gm, st, x, rope_pos, Int(token); prefill=prefill, shortlist=shortlist)[1]
end

function gpu_step_h!(gm::GPUModel, st::GPUState, token::Integer; prefill::Bool=false, shortlist::Bool=false)
    rope_pos = copy(st.rope_pos)
    x = embed(gm.m, token)
    return gpu_step_embed_h!(gm, st, x, rope_pos, Int(token); prefill=prefill, shortlist=shortlist)
end

function gpu_prefill_tokens!(gm::GPUModel, st::GPUState, tokens::AbstractVector{<:Integer}; on_token=nothing)
    lastlogits = Float32[]
    gm.in_prefill = true
    mtp_on = gm.has_mtp && gm.opts.mtp > 0 && st.mtp !== nothing
    prev_r = nothing
    for (i, t) in enumerate(tokens)
        if mtp_on && prev_r !== nothing
            gpu_mtp_step!(gm, st.mtp, prev_r, Int(t); head=false)
        end
        logits, r = gpu_step_h!(gm, st, t; prefill=true)
        lastlogits = logits
        prev_r = r
        on_token === nothing || on_token(1)
    end
    if mtp_on && !isempty(tokens)
        st.last_hid = prev_r
        st.mtp.pos = max(st.pos - 1, 0)
        empty!(st.mtp.pend); empty!(st.mtp.pend_hids)
    end
    gm.in_prefill = false
    expert_settle_prompt!(gm)
    return lastlogits
end

# --- speculative decode (MTP draft head) ---
function gpu_copy_array(dev, a)
    n = length(a)
    b = Mantle.devicearray(dev, Float32, (n,))
    n > 0 && gpu_launch!(dev, 256, copy_kernel!, b, 0, a, 0, n; ndrange = n)
    return b
end

function gpu_copy_back!(dev, dst, src)
    n = length(dst)
    n > 0 && gpu_launch!(dev, 256, copy_kernel!, dst, 0, src, 0, n; ndrange = n)
    return
end

function gpu_snapshot_state(gm::GPUModel, st::GPUState)
    dev = gm.ctxgpu.dev
    c = gm.m.cfg
    layers = Any[]
    for (idx, l) in enumerate(st.layers)
        if l isa GpuRecurrentState
            push!(layers, (conv = gpu_copy_array(dev, l.conv), s = gpu_copy_array(dev, l.s)))
        else
            pool = (c.idx_top_k > 0 && length(l.pool) > 1) ? gpu_copy_array(dev, l.pool) : nothing
            push!(layers, (pool = pool,))
        end
    end
    histcopy = c.n_embd_ple > 0 ? gpu_copy_array(dev, st.ple_hist) : nothing
    return GPUSnapshot(layers, st.pos, copy(st.rope_pos), histcopy, copy(st.ple_prev), st.ctx)
end

function gpu_restore_snapshot!(gm::GPUModel, st::GPUState, snap)
    dev = gm.ctxgpu.dev
    for (idx, l) in enumerate(st.layers)
        sl = snap.layers[idx]
        if l isa GpuRecurrentState
            gpu_copy_back!(dev, l.conv, sl.conv)
            gpu_copy_back!(dev, l.s, sl.s)
        elseif hasproperty(sl, :pool_slice) && sl.pool_slice !== nothing
            copy_slice_kernel!(dev, 256)(l.pool, sl.poff, sl.pool_slice, 0, sl.plen; ndrange = sl.plen)
        elseif sl.pool !== nothing
            gpu_copy_back!(dev, l.pool, sl.pool)
        end
    end
    if snap.ple_hist !== nothing && length(st.ple_hist) == length(snap.ple_hist)
        gpu_copy_back!(dev, st.ple_hist, snap.ple_hist)
    end
    st.pos = snap.pos
    st.rope_pos = copy(snap.rope_pos)
    st.ple_prev = copy(snap.ple_prev)
    return
end

"""Run verify tokens sequentially while saving recurrent/PLE/QSA snapshots so rejected
suffixes can be rolled back. Returns `(logits_per_token, hidden_per_token, snapshots)`."""
function gpu_verify_sequential!(gm::GPUModel, st::GPUState, toks::Vector{Int}; shortlist::Bool=false)
    nt = length(toks)
    snaps = Dict{Int,Any}()
    logits_list = Vector{Vector{Float32}}(undef, nt)
    hids = Vector{Any}(undef, nt)
    for i in 1:nt
        if i >= 2
            snaps[i - 1] = gpu_snapshot_state(gm, st)
        end
        l, r = gpu_step_h!(gm, st, toks[i]; prefill=false, shortlist=shortlist)
        logits_list[i] = l
        hids[i] = r
    end
    return logits_list, hids, snaps
end

function gpu_rollback_verify!(gm::GPUModel, st::GPUState, snaps, keep::Int, nt::Int, start_pos::Int)
    if keep < nt
        snap = snaps[keep]
        gpu_restore_snapshot!(gm, st, snap)
    else
        # final state is already the accepted prefix; only ensure position (already start+nt)
        st.pos = start_pos + keep
    end
    return
end

"""Speculative step with the MTP draft head. `t` is the next token predicted by
`last_hid` (the hidden stack of the last processed main token). Drafts up to `k`
tokens, verifies `[t, drafts...]`, keeps the accepted prefix, updates main MTP
state and positions, and returns `(accepted_drafts, next_token, proposed, accepted)`.
All emitted tokens have been noted in `smp`:
- `t` was already picked/noted by the caller;
- accepted drafts and the correction/next token are noted here.
"""
function gpu_spec_step!(gm::GPUModel, st::GPUState, smp::Sampler, t::Int, last_hid, k::Int)
    c = gm.m.cfg
    if gm.opts.mtp <= 0 || !gm.has_mtp || st.mtp === nothing || k <= 0 ||
       st.pos + k + 1 > gm.ctx
        logits, r = gpu_step_h!(gm, st, t; prefill=false, shortlist=use_short)
        st.last_hid = r
        nx = pick!(smp, logits)
        return (Int[], nx, 0, 0)
    end
    ms = st.mtp
    dev = gm.ctxgpu.dev
    p0 = ms.pos
    use_short = smp.temp <= 0.0f0 && gm.short !== nothing && gm.short.used
    adaptive = get(ENV, "STRATA_MTP_ADAPT", "1") != "0"
    ne = max(c.n_expert, 1)
    nmoe = c.n_layer + (gm.has_mtp ? 1 : 0)
    partially = gm.expert_nslots < nmoe * ne
    hits12 = count_ones(UInt32(ms.adapt_window & 0x0fff))
    hits6 = count_ones(UInt32(ms.adapt_window & 0x003f))
    k_eff = k
    if adaptive && k > 1
        if partially
            hi, mid = (11, 11)
            env_thr = get(ENV, "STRATA_MTP_ADAPT_THRESH", "")
            if !isempty(env_thr)
                parts = split(env_thr, ',')
                if length(parts) >= 2
                    try
                        hi = parse(Int, strip(parts[1])); mid = parse(Int, strip(parts[2]))
                    catch
                    end
                end
            end
            k_eff = hits12 >= hi ? k : (hits12 >= mid ? min(k, 2) : 1)
        else
            k_eff = (hits12 <= 2 && hits6 == 0) ? 1 : k
        end
    end
    # Plain bypass after repeated fully rejected drafts.
    if adaptive && ms.adapt_skip > 0
        ms.adapt_skip -= 1
        first = vcat(ms.pend, [t])
        nf = length(first)
        hids_first = Any[]
        for h in ms.pend_hids
            push!(hids_first, h)
        end
        push!(hids_first, last_hid)
        for (i, tok) in enumerate(first)
            gpu_mtp_step!(gm, ms, hids_first[i], tok; head=false, shortlist=use_short)
        end
        ms.pos = p0 + nf
        empty!(ms.pend); empty!(ms.pend_hids)
        logits, r = gpu_step_h!(gm, st, t; prefill=false, shortlist=use_short)
        st.last_hid = r
        nx = pick!(smp, logits)
        gm.expert_tokens += 1
        if !gm.expert_fixed && gm.expert_tokens % gm.expert_adapt_every == 0
            expert_adapt!(gm)
        end
        return (Int[], nx, 0, 0)
    end
    k = k_eff
    first = vcat(ms.pend, [t])
    nf = length(first)
    hids_first = Any[]
    for h in ms.pend_hids
        push!(hids_first, h)
    end
    push!(hids_first, last_hid)
    mtp_hid = nothing
    draft = 0
    for (i, tok) in enumerate(first)
        return_head = (i == nf)
        lm, r = gpu_mtp_step!(gm, ms, hids_first[i], tok; head=return_head, shortlist=(return_head && use_short))
        if return_head
            draft = argmax(lm)
            mtp_hid = r
        end
    end
    toks = Int[t, draft]
    for j in 1:(k - 1)
        lm, r = gpu_mtp_step!(gm, ms, mtp_hid, toks[j + 1]; head=true, shortlist=use_short)
        mtp_hid = r
        push!(toks, argmax(lm))
    end
    ms.pos = p0 + nf
    # verify [t, drafts...] with main model
    n_ple_layers = count(il -> has_layer_tensor(gm.m.w, il, "ple_key.weight"), 0:(c.n_layer - 1))
    qsa_active_layers = any(il -> il < c.n_layer && has_layer_tensor(gm.m.w, il, "indexer.k_proj.weight"), 0:(c.n_layer - 1))
    safe_last = c.idx_top_k > 0 ? 4 * (c.idx_top_k ÷ QSA_POOL) + (QSA_POOL - 2) : typemax(Int)
    can_batch_verify = gm.opts.chunk != 0 && !any(c.swa) && n_ple_layers <= 1 &&
                       !(qsa_active_layers && st.pos + k > safe_last)
    logits_list, hids, snaps = if can_batch_verify
        gpu_verify_batch!(gm, st, toks; shortlist=use_short)
    else
        gpu_verify_sequential!(gm, st, toks; shortlist=use_short)
    end
    nt = length(toks)
    accepted = 0
    next_tok = 0
    for i in 1:k
        draft_tok = toks[i + 1]
        acc, tok = accept_token!(smp, logits_list[i], draft_tok)
        if acc
            accepted += 1
        else
            next_tok = tok
            break
        end
    end
    keep = accepted + 1
    if accepted == k
        next_tok = pick!(smp, logits_list[keep])
    end
    if keep < nt
        snap = snaps[keep]
        gpu_restore_snapshot!(gm, st, snap)
    else
        st.pos = st.pos
    end
    gm.expert_tokens += keep
    if !gm.expert_fixed && gm.expert_tokens % gm.expert_adapt_every == 0
        expert_adapt!(gm)
    end
    # hidden states/positions for next spec call
    st.last_hid = hids[keep]
    ms.pend = toks[2:keep]
    empty!(ms.pend_hids)
    for i in 1:(keep - 1)
        push!(ms.pend_hids, hids[i])
    end
    ms.adapt_window = ((ms.adapt_window << 1) | (accepted > 0 ? 1 : 0)) & 0x0fff
    if adaptive && accepted == 0
        hits12b = count_ones(UInt32(ms.adapt_window & 0x0fff))
        hits6b = count_ones(UInt32(ms.adapt_window & 0x003f))
        low = partially ? (hits12b < 11) : (hits12b <= 2 && hits6b == 0)
        low && (ms.adapt_skip = 3)
    end
    return (toks[2:keep], next_tok, k, accepted)
end

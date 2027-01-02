# Scalar CPU reference forward for Qwen4 (qwen4exp), mirroring reference/RustingStrata/src/model.rs.

const PLE_NGRAM = 3
const PLE_KERNEL = 4
const PLE_HIST = (PLE_KERNEL - 1) * PLE_NGRAM
const QSA_POOL = 4

mutable struct Ple
    mult::Vector{UInt64}
    off::Vector{Int}
    vocab::Vector{Int}
    eos::Int
    heads_per_ngram::Int
    table::Tensor
    rows_mode::Symbol
    fd::Int
    file_off::Int
    row_bytes::Int
    cache::Dict{UInt64,Vector{UInt8}}
    cache_order::Vector{UInt64}
    cache_max::Int
    cache_lock::ReentrantLock
end

# --- KV cache ---
mutable struct KvBuf
    precision::Symbol # :f32, :f16, :q8, :q4, :q5, :q2
    data32::Vector{Float32}
    data16::Vector{Float16}
    data8::Vector{UInt8}
    hd::Int
    nkv::Int
end
KvBuf(p::Symbol=:f32; hd::Int=0, nkv::Int=0) = KvBuf(p, Float32[], Float16[], UInt8[], hd, nkv)
klen(k::KvBuf) = k.precision == :f16 ? length(k.data16) :
                 (k.precision == :f32 ? length(k.data32) : length(k.data8))
kprecision(k::KvBuf) = k.precision

function kresize!(k::KvBuf, n::Int)
    if k.precision == :f16
        resize!(k.data16, n)
    elseif k.precision == :f32
        resize!(k.data32, n)
    else
        resize!(k.data8, n)
    end
    return k
end

function kpush_row!(k::KvBuf, row::AbstractVector{Float32})
    if k.precision == :f16
        for x in row; push!(k.data16, Float16(x)); end
    else
        append!(k.data32, row)
    end
    return k
end

function kwrite_slice!(k::KvBuf, off::Int, row::AbstractVector{Float32})
    n = length(row)
    if k.precision == :f16
        @inbounds for i in 1:n; k.data16[off + i] = Float16(row[i]); end
    else
        @inbounds for i in 1:n; k.data32[off + i] = row[i]; end
    end
    return k
end

# quantized KV helpers
@inline _round_away(x::Float32) = x >= 0 ? floor(x + 0.5f0) : ceil(x - 0.5f0)
@inline function kv_put_u16!(v::Vector{UInt8}, o::Int, u::UInt16)
    v[o] = UInt8(u & 0xff); v[o + 1] = UInt8(u >> 8)
end
@inline kv_get_u16(v::AbstractVector{UInt8}, o::Int) = UInt16(v[o]) | (UInt16(v[o + 1]) << 8)
@inline kv_get_u32(v::AbstractVector{UInt8}, o::Int) = UInt32(v[o]) | (UInt32(v[o + 1]) << 8) | (UInt32(v[o + 2]) << 16) | (UInt32(v[o + 3]) << 24)
@inline function kv_put_u32!(v::Vector{UInt8}, o::Int, u::UInt32)
    v[o] = UInt8(u & 0xff); v[o + 1] = UInt8((u >> 8) & 0xff)
    v[o + 2] = UInt8((u >> 16) & 0xff); v[o + 3] = UInt8((u >> 24) & 0xff)
end
cpu_kv_rowbytes(mode::Symbol, hd::Int) = mode == :f32 ? 4 * hd : mode == :f16 ? 2 * hd :
    mode == :q8 ? hd + hd ÷ 16 : mode == :q4 ? hd ÷ 2 + hd ÷ 16 :
    mode == :q5 ? (hd ÷ 32) * 22 : mode == :q2 ? 3 * hd ÷ 8 : 2 * hd

function kv_encode_head!(k::KvBuf, headbase::Int, row, head::Int)
    hd = k.hd; mode = k.precision
    rb = cpu_kv_rowbytes(mode, hd)
    ro = headbase * rb
    hoff = head * hd
    if mode == :q8
        for b in 0:(hd ÷ 32 - 1)
            mx = 0.0f0
            for j in 0:31
                mx = max(mx, abs(row[hoff + b * 32 + j + 1]))
            end
            d = mx / 127.0f0
            for j in 0:31
                xv = row[hoff + b * 32 + j + 1]
                q = d == 0.0f0 ? 0.0f0 : clamp(_round_away(xv / d), -127.0f0, 127.0f0)
                k.data8[ro + b * 32 + j + 1] = reinterpret(UInt8, Int8(Int(q)))
            end
            kv_put_u16!(k.data8, ro + hd + 2 * b + 1, reinterpret(UInt16, Float16(d)))
        end
    elseif mode == :q4
        for b in 0:(hd ÷ 32 - 1)
            mx = 0.0f0
            for j in 0:31
                mx = max(mx, abs(row[hoff + b * 32 + j + 1]))
            end
            d = mx / 7.0f0
            for j in 0:15
                x0 = row[hoff + b * 32 + 2 * j + 1]; x1 = row[hoff + b * 32 + 2 * j + 2]
                q0 = d == 0.0f0 ? 0 : Int(clamp(_round_away(x0 / d), -7.0f0, 7.0f0))
                q1 = d == 0.0f0 ? 0 : Int(clamp(_round_away(x1 / d), -7.0f0, 7.0f0))
                k.data8[ro + b * 16 + j + 1] = UInt8(((q0 + 8) & 0x0f) | (((q1 + 8) & 0x0f) << 4))
            end
            kv_put_u16!(k.data8, ro + hd ÷ 2 + 2 * b + 1, reinterpret(UInt16, Float16(d)))
        end
    elseif mode == :q5
        for b in 0:(hd ÷ 32 - 1)
            mx = 0.0f0
            for j in 0:31; mx = max(mx, abs(row[hoff + b * 32 + j + 1])); end
            d = mx / 16.0f0
            qh = UInt32(0)
            for j in 0:31
                xv = row[hoff + b * 32 + j + 1]
                q = d == 0.0f0 ? 16.0f0 : clamp(_round_away(xv / d + 16.0f0), 0.0f0, 31.0f0)
                qi = Int(q)
                ((qi >> 4) & 1) != 0 && (qh |= UInt32(1) << j)
            end
            bo = ro + b * 22
            kv_put_u16!(k.data8, bo + 1, reinterpret(UInt16, Float16(d)))
            kv_put_u32!(k.data8, bo + 3, qh)
            for j in 0:15
                x0 = row[hoff + b * 32 + j + 1]; x1 = row[hoff + b * 32 + j + 16 + 1]
                q0 = d == 0.0f0 ? 16 : Int(clamp(_round_away(x0 / d + 16.0f0), 0.0f0, 31.0f0))
                q1 = d == 0.0f0 ? 16 : Int(clamp(_round_away(x1 / d + 16.0f0), 0.0f0, 31.0f0))
                k.data8[bo + 6 + j + 1] = UInt8((q0 & 0x0f) | ((q1 & 0x0f) << 4))
            end
        end
    elseif mode == :q2
        for b in 0:(hd ÷ 32 - 1)
            mnv = 1.0f30; mxv = -1.0f30
            for j in 0:31
                xv = row[hoff + b * 32 + j + 1]
                mnv = min(mnv, xv); mxv = max(mxv, xv)
            end
            dr = max(0.0f0, mxv - mnv) / 3.0f0
            for j in 0:7
                byte = UInt8(0)
                for kk in 0:3
                    xv = row[hoff + b * 32 + j * 4 + kk + 1]
                    q = dr == 0.0f0 ? 0 : Int(clamp(_round_away((xv - mnv) / dr), 0.0f0, 3.0f0))
                    byte |= UInt8((q & 3) << (2 * kk))
                end
                k.data8[ro + b * 8 + j + 1] = byte
            end
            kv_put_u16!(k.data8, ro + hd ÷ 4 + 2 * b + 1, reinterpret(UInt16, Float16(dr)))
            kv_put_u16!(k.data8, ro + hd ÷ 4 + hd ÷ 16 + 2 * b + 1, reinterpret(UInt16, Float16(mnv)))
        end
    end
    return
end

function kv_write_quant_row!(k::KvBuf, slot::Int, row::AbstractVector{Float32})
    hd = k.hd; nkv = k.nkv
    rb = cpu_kv_rowbytes(k.precision, hd)
    need = (slot * nkv + nkv) * rb
    length(k.data8) < need && resize!(k.data8, need)
    for h in 0:(nkv - 1)
        kv_encode_head!(k, slot * nkv + h, row, h)
    end
    return
end

function kwrite_row!(k::KvBuf, pos::Int, row::AbstractVector{Float32}, window::Int)
    if k.precision == :q8 || k.precision == :q4 || k.precision == :q5 || k.precision == :q2
        slot = window > 0 ? mod(pos, window) : pos
        kv_write_quant_row!(k, slot, row)
        return
    end
    if window == 0
        kpush_row!(k, row)
        return
    end
    width = length(row)
    maxelems = window * width
    slot = mod(pos, window)
    off = slot * width
    need = min((slot + 1) * width, maxelems)
    if klen(k) < need
        kresize!(k, need)
    end
    kwrite_slice!(k, off, row)
    return
end

function kv_load_q(k::KvBuf, headrow::Int, w::Int)
    hd = k.hd; mode = k.precision
    rb = cpu_kv_rowbytes(mode, hd)
    ro = headrow * rb + 1 # 1-based
    if mode == :q8
        d = Float32(reinterpret(Float16, kv_get_u16(k.data8, ro + hd + 2 * (w ÷ 32))))
        q = reinterpret(Int8, k.data8[ro + w])
        return Float32(q) * d
    elseif mode == :q4
        b = k.data8[ro + w ÷ 2]
        nib = (w & 1) == 0 ? (b & 0x0f) : (b >> 4)
        d = Float32(reinterpret(Float16, kv_get_u16(k.data8, ro + hd ÷ 2 + 2 * (w ÷ 32))))
        return Float32(Int(nib) - 8) * d
    elseif mode == :q5
        blk = w ÷ 32; bp = w & 31; j = bp & 15
        bo = ro + blk * 22
        d = Float32(reinterpret(Float16, kv_get_u16(k.data8, bo)))
        qh = kv_get_u32(k.data8, bo + 2)
        bb = k.data8[bo + 6 + j]
        clow = bp < 16 ? (bb & 0x0f) : (bb >> 4)
        code = Int(clow) | (Int((qh >> bp) & 1) << 4)
        return Float32(code - 16) * d
    elseif mode == :q2
        b = k.data8[ro + w ÷ 4]
        code = Int((b >> (2 * (w & 3))) & 3)
        d = Float32(reinterpret(Float16, kv_get_u16(k.data8, ro + hd ÷ 4 + 2 * (w ÷ 32))))
        mn = Float32(reinterpret(Float16, kv_get_u16(k.data8, ro + hd ÷ 4 + hd ÷ 16 + 2 * (w ÷ 32))))
        return Float32(code) * d + mn
    end
    return 0.0f0
end

# Q8 stores one scale per 32 values. Load it once per block while keeping
# the reference order of the dot product (no reassociation).
@inline function q8_scale(data, start, hd, block)
    Float32(reinterpret(Float16, kv_get_u16(data, start + hd + 2*block + 1)))
end

# A key contributes one scalar in column order. A value updates independent
# output lanes. Specialize on the weight type (nothing for keys) so both
# operations share the unpacking code without a branch inside the loop.
@inline kv_accumulate!(v, i, x, s, ::Nothing) = s + v[i] * x
@inline function kv_accumulate!(v, i, x, s, weight::Float32)
    v[i] += weight * x
    return s
end

# Full quantized heads only. Partial reads still use kv_load_q. Read each
# block's metadata once and consume packed bytes directly, with no scratch
# vector. Do not reassociate the sum or fold the scale into the weight:
# either change can alter the last bits of attention scores or activations.
@inline function kv_packed!(k, off, v, weight, ::Val{mode}) where mode
    hd = k.hd
    data = k.data8
    stride = cpu_kv_rowbytes(mode, hd)
    start = (off ÷ hd) * stride + 1
    1 <= start <= length(data) - stride + 1 || throw(BoundsError(data, start))
    s = 0f0
    for b in 0:(hd ÷ 32 - 1)
        col = 32*b
        if mode === :q4
            d = Float32(reinterpret(Float16, kv_get_u16(data, start + hd ÷ 2 + 2*b)))
            @inbounds for j in 0:15
                byte = data[start + 16*b + j]
                lo = Float32(Int32(byte & 0x0f) - Int32(8)) * d
                hi = Float32(Int32(byte >> 4) - Int32(8)) * d
                s = kv_accumulate!(v, col + 2*j + 1, lo, s, weight)
                s = kv_accumulate!(v, col + 2*j + 2, hi, s, weight)
            end
        elseif mode === :q5
            # Each byte pairs columns 16 apart. Visit the low half first
            # to keep the key reduction in exactly the scalar decoder's order.
            bo = start + 22*b
            d = Float32(reinterpret(Float16, kv_get_u16(data, bo)))
            bits = kv_get_u32(data, bo + 2)
            for half in 0:1
                @inbounds for j in 0:15
                    lane = 16*half + j
                    low = (data[bo + 6 + j] >> (4*half)) & 0x0f
                    high = ((bits >> lane) & 0x01) << 4
                    x = Float32(Int32(low | high) - Int32(16)) * d
                    s = kv_accumulate!(v, col + lane + 1, x, s, weight)
                end
            end
        else # Q2 stores separate arrays of scales and minima after the codes.
            sc = start + hd ÷ 4 + 2*b
            d = Float32(reinterpret(Float16, kv_get_u16(data, sc)))
            mn = Float32(reinterpret(Float16, kv_get_u16(data, sc + hd ÷ 16)))
            @inbounds for j in 0:7
                byte = data[start + 8*b + j]
                for lane in 0:3
                    x = Float32((byte >> (2*lane)) & 0x03) * d + mn
                    s = kv_accumulate!(v, col + 4*j + lane + 1, x, s, weight)
                end
            end
        end
    end
    return s
end

function kdot(k::KvBuf, off::Int, q::AbstractVector{Float32})
    s = 0.0f0
    n = length(q)
    hd = k.hd
    if k.precision == :f16
        @inbounds @simd for i in 1:n
            s += q[i] * Float32(k.data16[off + i])
        end
    elseif k.precision == :f32
        @inbounds @simd for i in 1:n
            s += q[i] * k.data32[off + i]
        end
    elseif k.precision == :q8 && hd == n && hd > 0 && hd % 32 == 0
        start = (off ÷ hd) * cpu_kv_rowbytes(:q8, hd)
        data = k.data8
        for b in 0:(hd ÷ 32 - 1)
            scale = q8_scale(data, start, hd, b)
            @inbounds for i in (32*b+1):(32*b+32)
                s += q[i] * (Float32(reinterpret(Int8, data[start+i])) * scale)
            end
        end
    elseif k.precision == :q4 && hd == n && hd > 0 && hd % 32 == 0
        return kv_packed!(k, off, q, nothing, Val(:q4))
    elseif k.precision == :q5 && hd == n && hd > 0 && hd % 32 == 0
        return kv_packed!(k, off, q, nothing, Val(:q5))
    elseif k.precision == :q2 && hd == n && hd > 0 && hd % 32 == 0
        return kv_packed!(k, off, q, nothing, Val(:q2))
    else
        headrow = hd > 0 ? off ÷ hd : 0
        @inbounds for i in 1:n
            s += q[i] * kv_load_q(k, headrow, i - 1)
        end
    end
    return s
end

function kaxpy!(k::KvBuf, off::Int, weight::Float32, out::AbstractVector{Float32})
    n = length(out)
    hd = k.hd
    if k.precision == :f16
        @inbounds @simd for i in 1:n
            out[i] += weight * Float32(k.data16[off + i])
        end
    elseif k.precision == :f32
        @inbounds @simd for i in 1:n
            out[i] += weight * k.data32[off + i]
        end
    elseif k.precision == :q8 && hd == n && hd > 0 && hd % 32 == 0
        start = (off ÷ hd) * cpu_kv_rowbytes(:q8, hd)
        data = k.data8
        for b in 0:(hd ÷ 32 - 1)
            scale = q8_scale(data, start, hd, b)
            @inbounds for i in (32*b+1):(32*b+32)
                out[i] += weight * (Float32(reinterpret(Int8, data[start+i])) * scale)
            end
        end
    elseif k.precision == :q4 && hd == n && hd > 0 && hd % 32 == 0
        kv_packed!(k, off, out, weight, Val(:q4))
    elseif k.precision == :q5 && hd == n && hd > 0 && hd % 32 == 0
        kv_packed!(k, off, out, weight, Val(:q5))
    elseif k.precision == :q2 && hd == n && hd > 0 && hd % 32 == 0
        kv_packed!(k, off, out, weight, Val(:q2))
    else
        headrow = hd > 0 ? off ÷ hd : 0
        @inbounds for i in 1:n
            out[i] += weight * kv_load_q(k, headrow, i - 1)
        end
    end
    return out
end

function krow_to_f32(k::KvBuf, off::Int, n::Int)
    if k.precision == :f16
        return Float32.(k.data16[off+1:off+n])
    elseif k.precision == :f32
        return copy(k.data32[off+1:off+n])
    end
    hd = k.hd
    headrow = hd > 0 ? off ÷ hd : 0
    return Float32[kv_load_q(k, headrow, i - 1) for i in 1:n]
end

ring_slot(pos::Int, window::Int) = window > 0 ? mod(pos, window) : pos

mutable struct RecurrentState
    conv::Vector{Float32}
    s::Vector{Float32}
end

mutable struct AttnState
    k::KvBuf
    v::KvBuf
    ik::Vector{Float32}
    window::Int
end

abstract type AbstractDecodeWorkspace end

mutable struct State
    layers::Vector{Any}
    pos::Int
    rope_pos::Vector{Int}
    kv_precision::Symbol
    ple_hist::Vector{Float32}
    ple_prev::Vector{Int}
    saved::Union{Nothing,Any}
    undo::Union{Nothing,Any}
    workspace::Union{Nothing,AbstractDecodeWorkspace}
end

function State(c::ModelConfig; kv_precision::Symbol=:f32)
    channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state
    layers = Any[]
    for (idx, kind) in enumerate(c.layers)
        if kind == :delta
            push!(layers, RecurrentState(zeros(Float32, max(c.ssm_conv - 1, 0) * channels),
                                         zeros(Float32, c.ssm_dt_rank * ssm_dv(c) * c.ssm_d_state)))
        else
            ik = Float32[]
            il0 = idx - 1
            window = (c.idx_top_k == 0 && get(c.swa, il0 + 1, false)) ? c.n_swa : 0
            push!(layers, AttnState(KvBuf(kv_precision; hd=c.head_dim, nkv=c.n_head_kv), KvBuf(kv_precision; hd=c.head_dim, nkv=c.n_head_kv), ik, window))
        end
    end
    plelen = c.n_embd_ple > 0 ? PLE_HIST * c.hc_n * c.n_embd : 0
    State(layers, 0, [0, 0, 0, 0], kv_precision, zeros(Float32, plelen), [-1, -1], nothing, nothing, nothing)
end

function reset_state!(st::State, c::ModelConfig)
    fresh = State(c; kv_precision=st.kv_precision)
    st.workspace = nothing
    st.layers = fresh.layers
    st.pos = 0
    st.rope_pos = [0, 0, 0, 0]
    st.ple_hist = fresh.ple_hist
    st.ple_prev = [-1, -1]
    st.saved = nothing
    st.undo = nothing
    return st
end

function clone_layers(layers::Vector{Any})
    out = Any[]
    for l in layers
        if l isa RecurrentState
            push!(out, RecurrentState(copy(l.conv), copy(l.s)))
        else
            k = KvBuf(l.k.precision; hd=l.k.hd, nkv=l.k.nkv); k.data32 = copy(l.k.data32); k.data16 = copy(l.k.data16); k.data8 = copy(l.k.data8)
            v = KvBuf(l.v.precision; hd=l.v.hd, nkv=l.v.nkv); v.data32 = copy(l.v.data32); v.data16 = copy(l.v.data16); v.data8 = copy(l.v.data8)
            push!(out, AttnState(k, v, copy(l.ik), l.window))
        end
    end
    return out
end

function snapshot_state(st::State)
    (layers=clone_layers(st.layers), pos=st.pos, rope_pos=copy(st.rope_pos),
     ple_hist=copy(st.ple_hist), ple_prev=copy(st.ple_prev))
end

function save_state!(st::State)
    st.saved = snapshot_state(st)
    return st
end

function restore_state!(st::State)
    s = st.saved
    s === nothing && error("no saved state")
    st.layers = clone_layers(s.layers)
    st.pos = s.pos
    st.rope_pos = copy(s.rope_pos)
    st.ple_hist = copy(s.ple_hist)
    st.ple_prev = copy(s.ple_prev)
    return st
end

function begin_rollback!(st::State)
    st.undo = snapshot_state(st)
    return st
end
function commit_rollback!(st::State)
    st.undo = nothing
    return st
end
function rollback_state!(st::State, keep_pos::Int=st.undo === nothing ? st.pos : st.undo.pos)
    u = st.undo
    u === nothing && error("no rollback journal")
    # Restore to saved start, then replay kept tokens is handled by caller for prefill.
    # For exact state cut at keep_pos, truncate KV/recurrent is caller responsibility.
    return st
end

# --- Model ---
mutable struct Model
    cfg::ModelConfig
    w::Weights
    ple::Union{Nothing,Ple}
    rope_cache::Dict{Tuple{Int,Float32,Int},Vector{NTuple{2,Float32}}}
end

function ple_setup(g::GGUF, c::ModelConfig, w::Weights; rows_mode::Symbol=:auto)
    c.n_embd_ple <= 0 && return nothing
    p(k) = "$(c.arch).ple.$k"
    getarr(k) = begin
        v = gget(g, p(k)); v === nothing && error("missing GGUF key $(p(k))")
        a = as_arr(v); a === nothing && error("$(p(k)): not an array")
        out = UInt64[]
        for x in a
            u = as_u64(x)
            u === nothing && error("$(p(k)): not integer")
            push!(out, u::UInt64)
        end
        out
    end
    getint(k) = begin
        v = gget(g, p(k)); v === nothing && error("missing GGUF key $(p(k))")
        as_u64(v) === nothing && error("$(p(k)): not integer")
        Int(as_u64(v)::UInt64)
    end
    heads_per_ngram = getint("heads_per_ngram")
    getint("ngram_size") == PLE_NGRAM || error("unsupported PLE geometry")
    heads_per_ngram > 0 || error("unsupported PLE geometry")
    getint("conv_kernel") == PLE_KERNEL || error("unsupported PLE geometry")
    table = get_tensor(w, PLE_TENSOR)
    mult = getarr("layer_multipliers")
    off = Int.(getarr("head_offsets"))
    vocab = Int.(getarr("head_vocab_sizes"))
    eos = getint("eos_token_id")
    heads = (PLE_NGRAM - 1) * heads_per_ngram
    length(mult) == PLE_NGRAM || error("bad PLE metadata")
    length(off) == heads || error("bad PLE metadata")
    length(vocab) == heads || error("bad PLE metadata")
    all(>(0), vocab) || error("bad PLE metadata")
    heads * c.n_embd_ple == c.n_embd || error("bad PLE metadata")
    need = maximum(o + v for (o, v) in zip(off, vocab))
    (table.cols == c.n_embd_ple && table.rows >= need) ||
        error("the n-gram table is $(table.cols) x $(table.rows), this model needs $(c.n_embd_ple) x $need")
    rb = row_bytes(table.ty, table.cols)
    fd = -1
    if rows_mode == :disk
        path = table.g.filepaths[table.file + 1]
        fd = ccall(:open, Cint, (Cstring, Cint), path, 0) # O_RDONLY
        fd < 0 && (fd = -1)
    elseif rows_mode == :ram
        madvise_bytes!(table.g.files[table.file + 1], table.byteoff, table.rows * rb, 3) # MADV_WILLNEED
    elseif rows_mode == :auto
        if get(ENV, "STRATA_PLE_RANDOM", "1") != "0"
            madvise_bytes!(table.g.files[table.file + 1], table.byteoff, table.rows * rb, 1) # MADV_RANDOM
        end
    end
    cbytes = 0
    cm = get(ENV, "STRATA_PLE_CACHE_MB", rows_mode == :disk ? "64" : "")
    if !isempty(cm)
        try cbytes = parse(Int, cm) * 1024 * 1024 catch end
    end
    cmax = rb > 0 && cbytes > 0 ? max(1, cbytes ÷ rb) : 0
    Ple(mult, off, vocab, eos, heads_per_ngram, table, rows_mode, fd,
        table.byteoff, rb, Dict{UInt64,Vector{UInt8}}(), UInt64[], cmax, ReentrantLock())
end

function replace_nextn(c::ModelConfig, n::Int)
    ModelConfig(c.arch, c.n_layer, n, c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_rot,
                c.mrope_sections, c.rope_base, c.eps, c.n_vocab, c.n_ff, c.n_expert,
                c.n_expert_used, c.n_ff_exp, c.n_ff_shexp, c.n_dense, c.expert_weights_scale,
                c.router_sigmoid, c.n_swa, c.swa, c.rope_layer, c.attn_sinks, c.ssm_d_inner,
                c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank, c.ssm_conv, c.hc_n, c.hc_rank,
                c.n_embd_ple, c.idx_n_head, c.idx_head_dim, c.idx_top_k, c.layers, c.q_gate,
                c.k_interleave, c.aliases, c.phys_layer)
end

function model_load(g::GGUF; aux::Union{Nothing,GGUF}=nothing, opts::Union{Nothing,EngineOptions}=nothing,
                    ple_rows::Union{Nothing,Symbol}=nothing)
    c = config_from_gguf(g)
    w = weights_new(g, aux)
    if !validate_weights(w, c.n_layer)
        c = replace_nextn(c, 0)
    end
    rmode = ple_rows !== nothing ? ple_rows : (opts !== nothing ? opts.ple_rows : :auto)
    ple = c.n_embd_ple > 0 ? ple_setup(g, c, w; rows_mode=rmode) : nothing
    return Model(c, w, ple, Dict{Tuple{Int,Float32,Int},Vector{NTuple{2,Float32}}}())
end

# --- matrix ops ---
function matvec!(out::Vector{Float32}, t::Tensor, x::AbstractVector{Float32})
    t.cols == length(x) || error("matvec dimension: $(t.cols) cols, input $(length(x))")
    length(out) == t.rows || resize!(out, t.rows)
    rowbuf = Vector{Float32}(undef, t.cols)
    for r in 0:(t.rows - 1)
        tensor_dequant_row!(t, r, rowbuf)
        s = 0.0f0
        @inbounds @simd for i in 1:t.cols
            s += rowbuf[i] * x[i]
        end
        out[r + 1] = s
    end
    return out
end

function matvec(t::Tensor, x::AbstractVector{Float32})
    out = Vector{Float32}(undef, t.rows)
    matvec!(out, t, x)
end

function matvec_fast(t::Tensor, x::AbstractVector{Float32})
    return cpu_matvec(t, x)
end

mv(m::Model, t::Tensor, x::AbstractVector{Float32}) = matvec_fast(t, x)
mv(t::Tensor, x::AbstractVector{Float32}) = matvec_fast(t, x)

function fvec(m::Model, il::Integer, suffix::String, len::Int)
    t = layer_tensor(m.w, il, suffix)
    t.cols == 1 && t.rows == len && (return tensor_to_f32(t))
    t.rows == 1 && t.cols == len && (return tensor_to_f32(t))
    out = tensor_to_f32(t)
    length(out) == len || error("tensor blk.$il.$suffix: layout $(t.cols)x$(t.rows), expected $len")
    return out
end

# --- RoPE / norms ---
function rope_cs(m::Model, il::Int, n_rot::Int, pos::Int)
    key = (n_rot, m.cfg.rope_base, pos)
    return get!(m.rope_cache, key) do
        rope_cs(n_rot, m.cfg.rope_base, pos)
    end
end

function apply_rope!(m::Model, il::Int, x::AbstractVector{Float32}, pos::Int, rope_pos::Vector{Int})
    c = m.cfg
    if c.mrope_sections !== nothing
        rope_mrope!(x, c.n_rot, rope_pos, c.mrope_sections, c.rope_base)
    elseif c.n_rot > 0
        apply_rope_cs!(x, rope_cs(m, il, c.n_rot, pos))
    end
    return x
end

function gnorm!(m::Model, x::AbstractVector{Float32}, w::AbstractVector{Float32}, out::AbstractVector{Float32})
    n = m.cfg.n_embd
    fill!(out, 0.0f0)
    nstreams = min(length(x) ÷ n, length(w) ÷ n)
    for s in 0:(nstreams - 1)
        xo = s * n + 1; wo = s * n + 1; oo = s * n + 1
        rms_norm!(view(out, oo:oo+n-1), view(x, xo:xo+n-1), view(w, wo:wo+n-1), m.cfg.eps)
    end
    return out
end

# --- PLE ---
function ple_append_rows!(m::Model, prev::Vector{Int}, token::Int, rows::Vector{UInt64})
    p = m.ple
    p === nothing && return rows
    # The n-gram has a fixed width. Do not allocate a three-element array
    # per token, and never cross an EOS boundary when looking backwards.
    cut = prev[1] < 0 || prev[1] == p.eos
    ctx = (token, cut ? p.eos : prev[1],
           cut || prev[2] < 0 ? p.eos : prev[2])
    old0 = prev[1]
    prev[1] = token
    prev[2] = old0
    for n in 2:3
        mm = UInt64(ctx[1]) * p.mult[1]
        for j in 2:n
            mm ⊻= UInt64(ctx[j]) * p.mult[j]
        end
        for h in ((n - 2) * p.heads_per_ngram):((n - 1) * p.heads_per_ngram - 1)
            push!(rows, mm % UInt64(p.vocab[h + 1]) + UInt64(p.off[h + 1]))
        end
    end
    return rows
end

function ple_rows(m::Model, prev::Vector{Int}, token::Integer)
    rows = UInt64[]
    ple_append_rows!(m, prev, Int(token), rows)
end

function ple_read_one_row!(p::Ple, row::UInt64, dst::SubArray{Float32,1,Vector{Float32},Tuple{UnitRange{Int64}},true})
    d = length(dst)
    if p.rows_mode == :disk && p.fd >= 0
        buf = nothing
        if p.cache_max > 0
            # Avoid a captured mutable binding even on the in-memory path.
            @lock p.cache_lock buf = get(p.cache, row, nothing)
        end
        if buf === nothing
            buf = Vector{UInt8}(undef, p.row_bytes)
            nread = ccall(:pread, Cssize_t, (Cint, Ptr{UInt8}, Csize_t, Int64),
                          p.fd, buf, p.row_bytes, Int64(p.file_off + Int(row) * p.row_bytes))
            nread == p.row_bytes || error("PLE row $row: short read")
            if p.cache_max > 0
                @lock p.cache_lock begin
                    if !haskey(p.cache, row)
                        if length(p.cache) >= p.cache_max
                            evicted = popfirst!(p.cache_order)
                            delete!(p.cache, evicted)
                        end
                        p.cache[row] = buf
                        push!(p.cache_order, row)
                    end
                end
            end
            @static if Sys.islinux()
                if p.cache_max == 0
                    ccall(:posix_fadvise, Cint, (Cint, Int64, Int64, Cint), p.fd,
                          Int64(p.file_off + Int(row) * p.row_bytes), Int64(p.row_bytes), 4)
                end
            end
        end
        dequant_row!(p.table.ty, buf, dst)
        if p.table.scale != 1.0f0
            @inbounds for j in eachindex(dst); dst[j] *= p.table.scale; end
        end
    else
        tensor_dequant_row!(p.table, Int(row), dst)
    end
    return nothing
end

function ple_read!(m::Model, rows::Vector{UInt64}, out::AbstractVector{Float32})
    p = m.ple
    p === nothing && return out
    d = m.cfg.n_embd_ple
    length(out) == length(rows) * d || error("ple_read: $(length(rows)) rows into $(length(out)) values")
    nr = length(rows)
    if nr > 1 && Threads.nthreads() > 1 && p.rows_mode == :disk && p.fd >= 0
        Threads.@threads for i in 1:nr
            dst = view(out, ((i - 1) * d + 1):(i * d))
            ple_read_one_row!(p, rows[i], dst)
        end
    else
        for i in 1:nr
            dst = view(out, ((i - 1) * d + 1):(i * d))
            ple_read_one_row!(p, rows[i], dst)
        end
    end
    return out
end

function ple_embed(m::Model, prev::Vector{Int}, token::Integer)
    p = m.ple
    p === nothing && return Float32[]
    rows = ple_rows(m, prev, token)
    emb = Vector{Float32}(undef, m.cfg.n_embd)
    ple_read!(m, rows, emb)
    return emb
end

function ple_mix!(m::Model, il::Int, r::AbstractVector{Float32}, key_raw::AbstractVector{Float32},
                  value::AbstractVector{Float32}, hist::Vector{Float32}, ws=nothing)
    c = m.cfg
    n = c.n_embd
    d = length(r)
    hc = d ÷ n
    key = ws === nothing ? Vector{Float32}(undef, d) : ws.ple_key
    query = ws === nothing ? Vector{Float32}(undef, d) : ws.ple_query
    gnorm!(m, key_raw, (ws === nothing ? fvec(m, il, "ple_norm_key.weight", d) : ws.layers[il+1].norms[:ple_norm_key]), key)
    gnorm!(m, r, (ws === nothing ? fvec(m, il, "ple_norm_query.weight", d) : ws.layers[il+1].norms[:ple_norm_query]), query)
    gated = ws === nothing ? Vector{Float32}(undef, d) : ws.ple_gated
    for ch in 0:(hc - 1)
        off = ch * n
        s = 0.0f0
        for i in 1:n
            s += key[off + i] * query[off + i]
        end
        s /= sqrt(Float32(n))
        sign = s > 0 ? 1.0f0 : (s < 0 ? -1.0f0 : 0.0f0)
        gate = sigmoid(sign * sqrt(max(abs(s), 1.0f-6)))
        for i in 1:n
            gated[off + i] = value[i] * gate
        end
    end
    norm = ws === nothing ? Vector{Float32}(undef, d) : ws.ple_norm
    gnorm!(m, gated, (ws === nothing ? fvec(m, il, "ple_norm_conv.weight", d) : ws.layers[il+1].norms[:ple_norm_conv]), norm)
    kw = (ws === nothing ? fvec(m, il, "ple_conv1d.weight", PLE_KERNEL * d) : ws.layers[il+1].norms[:ple_conv1d])
    # kw layout: channel i, tap k => kw[i*PLE_KERNEL + k] (0-based)
    for i in 0:(d - 1)
        acc = kw[i * PLE_KERNEL + PLE_KERNEL] * norm[i + 1]
        for k in 0:(PLE_KERNEL - 2)
            acc += kw[i * PLE_KERNEL + k + 1] * hist[k * PLE_NGRAM * d + i + 1]
        end
        r[i + 1] += gated[i + 1] + silu(acc)
    end
    # shift history: hist[1:8d] = hist[d+1:9d], then last d = norm
    if length(hist) > d
        copyto!(hist, 1, hist, d + 1, length(hist) - d)
    end
    copyto!(hist, (PLE_HIST - 1) * d + 1, norm, 1, d)
    return r
end

# --- hyper-connections ---
function hc_read(m::Model, r::AbstractVector{Float32}, prefix::String; with_inject::Bool=true)
    c = m.cfg
    n = c.n_embd
    hc_n = c.hc_n
    hcf = Float32(hc_n)
    normw = tensor_to_f32(get_tensor(m.w, prefix * "norm.weight"))
    length(normw) == length(r) || error("hc norm length mismatch: $(length(normw)) vs $(length(r))")
    xn = Vector{Float32}(undef, length(r))
    gnorm!(m, r, normw, xn)
    down = get_tensor(m.w, prefix * "down.weight")
    lo = mv(down, xn)
    for i in eachindex(lo)
        lo[i] = silu(lo[i] / hcf)
    end
    up = mv(get_tensor(m.w, prefix * "up.weight"), lo)
    mixed = zeros(Float32, n)
    for s in 0:(hc_n - 1)
        off = s * n
        for j in 1:n
            mixed[j] += xn[off + j] * sigmoid(up[off + j]) / hcf
        end
    end
    inj = Float32[]
    if with_inject && has_tensor(m.w, prefix * "inject.weight")
        inj = mv(get_tensor(m.w, prefix * "inject.weight"), xn)
    end
    return mixed, inj
end

function hc_write!(r::AbstractVector{Float32}, out::AbstractVector{Float32}, inj::AbstractVector{Float32})
    n = length(out)
    hc = length(inj)
    hc == 0 && return r
    hcf = Float32(hc)
    for sc in 0:(hc - 1)
        w = 2.0f0 * sigmoid(inj[sc + 1] / hcf)
        off = sc * n
        for i in 1:n
            r[off + i] += out[i] * w
        end
    end
    return r
end

# --- DeltaNet ---
function deltanet_mix!(m::Model, il::Int, qkv::AbstractVector{Float32}, z::AbstractVector{Float32},
                       beta_raw::AbstractVector{Float32}, alpha_raw::AbstractVector{Float32},
                       conv::Vector{Float32}, s::Vector{Float32}, ws=nothing)
    c = m.cfg
    dk = c.ssm_d_state; nk = c.ssm_n_group; nv = c.ssm_dt_rank
    dv = ssm_dv(c)
    channels = c.ssm_d_inner + 2 * nk * dk
    kw = c.ssm_conv
    # Keep one recurrence implementation. Only buffer ownership and the
    # source of the immutable weights differ between reference and workspace.
    if ws === nothing
        beta = similar(beta_raw)
        dt_bias = tensor_to_f32(layer_tensor(m.w, il, "ssm_dt.bias"))
        a = tensor_to_f32(layer_tensor(m.w, il, "ssm_a"))
        g = similar(alpha_raw)
        w = fvec(m, il, "ssm_conv1d.weight", channels * kw)
        y = Vector{Float32}(undef, channels)
        norm_w = tensor_to_f32(layer_tensor(m.w, il, "ssm_norm.weight"))
    else
        norms = ws.layers[il+1].norms
        w, norm_w = norms[:ssm_conv1d], norms[:ssm_norm]
        dt_bias, a = norms[:ssm_dt], norms[:ssm_a]
        # Both raw projections are dead after this transform.
        beta, g, y = beta_raw, alpha_raw, ws.conv_out
    end
    # An explicit loop also avoids capturing the branch-local weight vectors
    # in a comprehension, which would box every scalar in the hot path.
    for i in 1:nv
        beta[i] = sigmoid(beta_raw[i])
        g[i] = softplus(alpha_raw[i] + dt_bias[i]) * a[i]
    end
    for ch in 0:(channels - 1)
        acc = 0.0f0
        for k in 0:(kw - 2)
            acc += conv[k * channels + ch + 1] * w[ch * kw + k + 1]
        end
        acc += qkv[ch + 1] * w[ch * kw + kw]
        y[ch + 1] = silu(acc)
    end
    # update conv
    if kw >= 2
        if length(conv) > channels
            copyto!(conv, 1, conv, channels + 1, length(conv) - channels)
        end
        copyto!(conv, (kw - 2) * channels + 1, qkv, 1, channels)
    end
    q = view(y, 1:(nk * dk))
    k = view(y, (nk * dk + 1):(2 * nk * dk))
    v = view(y, (2 * nk * dk + 1):channels)
    for hd in 0:(2 * nk - 1)
        off = hd * dk + 1
        l2_norm!(view(y, off:(off + dk - 1)), c.eps)
    end
    scale = 1.0f0 / sqrt(Float32(dk))
    gate = c.arch == "qwen4exp" ? sigmoid : silu
    out = ws === nothing ? Vector{Float32}(undef, nv * dv) : ws.delta_out
    for vh in 0:(nv - 1)
        kh = c.k_interleave ? vh ÷ (nv ÷ nk) : vh % nk
        qh = view(q, (kh * dk + 1):((kh + 1) * dk))
        khv = view(k, (kh * dk + 1):((kh + 1) * dk))
        vv = view(v, (vh * dv + 1):((vh + 1) * dv))
        sm_off = vh * dv * dk
        decay = exp(g[vh + 1])
        for idx in (sm_off + 1):(sm_off + dv * dk)
            s[idx] *= decay
        end
        o = ws === nothing ? Vector{Float32}(undef, dv) : ws.delta_head
        for j in 0:(dv - 1)
            row_off = sm_off + j * dk
            sk = 0.0f0
            for i in 0:(dk - 1)
                sk += s[row_off + i + 1] * khv[i + 1]
            end
            d = beta[vh + 1] * (vv[j + 1] - sk)
            for i in 0:(dk - 1)
                s[row_off + i + 1] += d * khv[i + 1]
            end
            o[j + 1] = 0.0f0
            for i in 0:(dk - 1)
                o[j + 1] += s[row_off + i + 1] * qh[i + 1]
            end
            o[j + 1] *= scale
        end
        oh = view(out, (vh * dv + 1):((vh + 1) * dv))
        rms_norm!(oh, o, norm_w, c.eps)
        zoff = vh * dv
        for i in 1:dv
            oh[i] *= gate(z[zoff + i])
        end
    end
    return out
end

function deltanet(m::Model, il::Int, h::AbstractVector{Float32}, conv::Vector{Float32}, s::Vector{Float32})
    qkv = mv(layer_tensor(m.w, il, "attn_qkv.weight"), h)
    z = mv(layer_tensor(m.w, il, "attn_gate.weight"), h)
    beta = mv(layer_tensor(m.w, il, "ssm_beta.weight"), h)
    alpha = mv(layer_tensor(m.w, il, "ssm_alpha.weight"), h)
    out = deltanet_mix!(m, il, qkv, z, beta, alpha, conv, s)
    return mv(layer_tensor(m.w, il, "ssm_out.weight"), out)
end

# --- QSA ---
function qsa_append!(m::Model, il::Int, ik::Vector{Float32}, raw::AbstractVector{Float32}, pos::Int, ws=nothing)
    d = m.cfg.idx_head_dim
    start = (pos ÷ QSA_POOL) * d
    if mod(pos, QSA_POOL) == 0
        klen = start + d
        length(ik) < klen && resize!(ik, klen)
        length(ik) > klen && resize!(ik, klen)
        for i in 1:d
            ik[start + i] = 0.0f0
        end
    end
    for i in 1:d
        ik[start + i] += raw[i] / Float32(QSA_POOL)
    end
    if mod(pos + 1, QSA_POOL) == 0
        blockstart = pos + 1 - QSA_POOL
        if ws !== nothing
            # A completed block rotates at its first token, not at the last
            # token that triggered this update. Leave the current RoPE table intact.
            block = view(ik, start+1:start+d)
            rms_norm!(block, block, ws.layers[il+1].norms[:index_k], m.cfg.eps)
            fill!(ws.block_pos, blockstart)
            hybrid_rope!(ws.block_cs, m.cfg, blockstart, ws.block_pos)
            apply_rope_cs!(block, ws.block_cs)
            return
        end
        block = ik[start+1:start+d]
        normw = tensor_to_f32(layer_tensor(m.w, il, "indexer.k_norm.weight"))
        mean = copy(block)
        rms_norm!(block, mean, normw, m.cfg.eps)
        # rope at blockstart (block start position)
        apply_rope!(m, il, block, blockstart, [blockstart, blockstart, blockstart, blockstart])
        copyto!(ik, start + 1, block, 1, d)
    end
    return
end

function qsa_select(m::Model, il::Int, qr::AbstractVector{Float32}, ik::Vector{Float32}, pos::Int,
                    rope_pos::Vector{Int}, ws=nothing)
    c = m.cfg
    nh = c.idx_n_head; d = c.idx_head_dim
    nb = (pos + 1) ÷ QSA_POOL
    top = c.idx_top_k ÷ QSA_POOL
    qn = ws === nothing ? tensor_to_f32(layer_tensor(m.w, il, "indexer.q_norm.weight")) : ws.layers[il+1].norms[:index_q]
    q = ws === nothing ? Vector{Float32}(undef, nh * d) : qr
    for i in 0:(nh - 1)
        qh = view(q, (i * d + 1):((i + 1) * d))
        rms_norm!(qh, view(qr, (i * d + 1):((i + 1) * d)), qn, c.eps)
        ws === nothing ? apply_rope!(m, il, qh, pos, rope_pos) : apply_rope_cs!(qh, ws.cs)
    end
    score = ws === nothing ? Vector{Float32}(undef, nb) : resize!(ws.block_scores, nb)
    scale = sqrt(Float32(d))
    for b in 0:(nb - 1)
        s = 0.0f0
        for i in 0:(nh - 1)
            qoff = i * d
            koff = b * d
            dot = 0.0f0
            for j in 1:d
                dot += q[qoff + j] * ik[koff + j]
            end
            s += max(dot, 0.0f0)
        end
        score[b + 1] = s / scale
    end
    blocks = ws === nothing ? top_k(score, top) : select_indices!(ws.blocks, score, top)
    # Attention accumulates in token order, independently of the QSA ranking.
    sort!(blocks; alg=QuickSort)
    cells = ws === nothing ? Int[] : empty!(ws.cells)
    for b in blocks
        for x in (b * QSA_POOL):(b * QSA_POOL + QSA_POOL - 1)
            push!(cells, x)
        end
    end
    for x in (nb * QSA_POOL):pos
        push!(cells, x)
    end
    return cells
end

function qsa(m::Model, il::Int, h::AbstractVector{Float32}, ik::Vector{Float32}, pos::Int,
             rope_pos::Vector{Int})
    c = m.cfg
    if c.idx_top_k == 0 || il >= c.n_layer || !has_layer_tensor(m.w, il, "indexer.k_proj.weight")
        return nothing
    end
    raw = mv(layer_tensor(m.w, il, "indexer.k_proj.weight"), h)
    qsa_append!(m, il, ik, raw, pos)
    if (pos + 1) ÷ QSA_POOL <= c.idx_top_k ÷ QSA_POOL
        return nothing
    end
    qr = mv(layer_tensor(m.w, il, "indexer.q_proj.weight"), h)
    return qsa_select(m, il, qr, ik, pos, rope_pos)
end

# --- attention ---
# Dense windows are contiguous. Only sparse QSA needs an explicit index vector.
function attention_cells(m::Model, il::Int, pos::Int)
    c = m.cfg
    if il < length(c.swa) && c.swa[il + 1]
        return max(0, pos + 1 - c.n_swa):pos
    end
    return 0:pos
end

function attn_mix!(m::Model, il::Int, qg::AbstractVector{Float32}, kraw::AbstractVector{Float32},
                   v::AbstractVector{Float32}, kc::KvBuf, vc::KvBuf, window::Int,
                   cells::AbstractVector{Int}, pos::Int, rope_pos::Vector{Int}, ws=nothing)
    c = m.cfg
    use_rope = il < length(c.rope_layer) ? c.rope_layer[il + 1] : true
    # Both workspace constructors exclude sinks. Keep lazy weight lookup
    # confined to the general decoder, including during type inference.
    sinks = ws === nothing && c.attn_sinks ? tensor_to_f32(layer_tensor(m.w, il, "attn_sinks.weight")) : nothing
    hd = c.head_dim; nh = c.n_head; nkv = c.n_head_kv
    qs = c.q_gate ? 2 * hd : hd
    # Workspace projections are private, so normalization can overwrite them.
    qn = ws === nothing ? tensor_to_f32(layer_tensor(m.w, il, "attn_q_norm.weight")) : ws.layers[il+1].qnorm
    kn = ws === nothing ? tensor_to_f32(layer_tensor(m.w, il, "attn_k_norm.weight")) : ws.layers[il+1].knorm
    q = ws === nothing ? Vector{Float32}(undef, nh * hd) : ws.q
    for i in 0:(nh - 1)
        qo = i * hd + 1
        src = view(qg, (i * qs + 1):(i * qs + hd))
        qh = view(q, qo:(qo + hd - 1))
        rms_norm!(qh, src, qn, c.eps)
        use_rope && (ws === nothing ? apply_rope!(m, il, qh, pos, rope_pos) : apply_rope_cs!(qh, ws.cs))
    end
    k = ws === nothing ? Vector{Float32}(undef, nkv * hd) : ws.k
    for i in 0:(nkv - 1)
        ko = i * hd + 1
        src = view(kraw, (i * hd + 1):((i + 1) * hd))
        kh = view(k, ko:(ko + hd - 1))
        rms_norm!(kh, src, kn, c.eps)
        use_rope && (ws === nothing ? apply_rope!(m, il, kh, pos, rope_pos) : apply_rope_cs!(kh, ws.cs))
    end
    kwrite_row!(kc, pos, k, window)
    kwrite_row!(vc, pos, v, window)
    scale = 1.0f0 / sqrt(Float32(hd))
    out = ws === nothing ? zeros(Float32, nh * hd) : fill!(ws.mixed, 0f0)
    # Each query in a GQA group sees the same packed key/value row.
    # Keep the general path for sinks, single-query groups and float/Q8
    # caches, whose direct loads are cheaper than staging a decoded row.
    if ws !== nothing && nh > nkv && nh % nkv == 0 && hd % 32 == 0 &&
       kc.hd == vc.hd == hd && packed_head(kc) && packed_head(vc)
        # Amortize worker startup over enough positions. Parallelize across
        # KV groups only, leaving each head's arithmetic order unchanged.
        parallel = nkv > 1 && Threads.nthreads() > 1 && length(cells)*hd >= 2048
        grouped_attention!(out, ws.scores, q, kc, vc, cells, window, hd, nh, nkv, scale, parallel)
    else
        sc = ws === nothing ? Vector{Float32}(undef, length(cells)) : resize!(ws.scores, length(cells))
        for i in 0:(nh - 1)
            g = i ÷ (nh ÷ nkv)
            qh = view(q, (i * hd + 1):((i + 1) * hd))
            for (ci, t) in enumerate(cells)
                slot = ring_slot(t, window)
                off = (slot * nkv + g) * hd
                sc[ci] = kdot(kc, off, qh) * scale
            end
            softmax_sink!(sc, sinks === nothing ? nothing : sinks[i + 1])
            oh = view(out, (i * hd + 1):((i + 1) * hd))
            for (ci, t) in enumerate(cells)
                slot = ring_slot(t, window)
                off = (slot * nkv + g) * hd
                kaxpy!(vc, off, sc[ci], oh)
            end
        end
    end
    if c.q_gate
        for i in 0:(nh - 1)
            oh = view(out, (i * hd + 1):((i + 1) * hd))
            gate = view(qg, (i * qs + hd + 1):((i + 1) * qs))
            for j in 1:hd
                oh[j] *= sigmoid(gate[j])
            end
        end
    end
    return out
end

function attention(m::Model, il::Int, h::AbstractVector{Float32}, kc::KvBuf, vc::KvBuf,
                   window::Int, ik::Vector{Float32}, pos::Int, rope_pos::Vector{Int})
    cells = qsa(m, il, h, ik, pos, rope_pos)
    cells === nothing && (cells = attention_cells(m, il, pos))
    qg = mv(layer_tensor(m.w, il, "attn_q.weight"), h)
    kraw = mv(layer_tensor(m.w, il, "attn_k.weight"), h)
    v = mv(layer_tensor(m.w, il, "attn_v.weight"), h)
    out = attn_mix!(m, il, qg, kraw, v, kc, vc, window, cells, pos, rope_pos)
    return mv(layer_tensor(m.w, il, "attn_output.weight"), out)
end

# --- FFN / MoE ---
function ffn_apply(m::Model, il::Int, gate::Tensor, up::Tensor, down::Tensor, h::AbstractVector{Float32})
    a = mv(gate, h)
    u = mv(up, h)
    for i in eachindex(a)
        a[i] = silu(a[i]) * u[i]
    end
    return mv(down, a)
end

function dense_ffn(m::Model, il::Int, h::AbstractVector{Float32})
    ffn_apply(m, il,
              layer_tensor(m.w, il, "ffn_gate.weight"),
              layer_tensor(m.w, il, "ffn_up.weight"),
              layer_tensor(m.w, il, "ffn_down.weight"), h)
end

function route_experts(m::Model, il::Int, h::AbstractVector{Float32})
    c = m.cfg
    gate = layer_tensor(m.w, il, "ffn_gate_inp.weight")
    p = mv(gate, h)
    c.router_sigmoid ? (p .= sigmoid.(p)) : softmax!(p)
    k = c.n_expert_used
    top = top_k(p, k)
    sump = max(sum((p[e + 1] for e in top); init = 0.0f0), 6.103515625f-5)
    scale = 1.0f0 / sump * (c.expert_weights_scale == 0 ? 1.0f0 : c.expert_weights_scale)
    return [(e, p[e + 1] * scale) for e in top]
end

function project_expert(m::Model, il::Int, e::Int, h::AbstractVector{Float32})
    c = m.cfg
    n = c.n_expert
    gt = tensor_expert(layer_tensor(m.w, il, "ffn_gate_exps.weight"), e, n)
    ut = tensor_expert(layer_tensor(m.w, il, "ffn_up_exps.weight"), e, n)
    dt_ = tensor_expert(layer_tensor(m.w, il, "ffn_down_exps.weight"), e, n)
    return ffn_apply(m, il, gt, ut, dt_, h)
end

function moe(m::Model, il::Int, h::AbstractVector{Float32})
    c = m.cfg
    route = route_experts(m, il, h)
    y = zeros(Float32, c.n_embd)
    for (e, w) in route
        o = project_expert(m, il, e, h)
        for i in 1:c.n_embd
            y[i] += w * o[i]
        end
    end
    if has_layer_tensor(m.w, il, "ffn_up_shexp.weight")
        s = 1.0f0
        if has_layer_tensor(m.w, il, "ffn_gate_inp_shexp.weight")
            s = sigmoid(mv(layer_tensor(m.w, il, "ffn_gate_inp_shexp.weight"), h)[1])
        end
        sh = ffn_apply(m, il,
                       layer_tensor(m.w, il, "ffn_gate_shexp.weight"),
                       layer_tensor(m.w, il, "ffn_up_shexp.weight"),
                       layer_tensor(m.w, il, "ffn_down_shexp.weight"), h)
        for i in 1:c.n_embd
            y[i] += s * sh[i]
        end
    end
    return y
end

# --- embedding / forward ---
function embed(m::Model, token::Integer)
    t = get_tensor(m.w, "token_embd.weight")
    idx = clamp(Int(token), 0, max(m.cfg.n_vocab - 1, 0))
    out = Vector{Float32}(undef, m.cfg.n_embd)
    tensor_dequant_row!(t, idx, out)
    return out
end

function step_embed_hc(m::Model, st::State, x::Vector{Float32}, rope_pos::Vector{Int}, token::Integer)
    c = m.cfg
    hc_n = c.hc_n
    r = repeat(x, hc_n)
    emb = ple_embed(m, st.ple_prev, token)
    for il in 0:(c.n_layer - 1)
        if has_layer_tensor(m.w, il, "ple_key.weight")
            key = mv(layer_tensor(m.w, il, "ple_key.weight"), emb)
            value = mv(layer_tensor(m.w, il, "ple_value.weight"), emb)
            ple_mix!(m, il, r, key, value, st.ple_hist)
        end
        h, inj = hc_read(m, r, "blk.$il.hc_attn_")
        ls = st.layers[il + 1]
        mix = if ls isa RecurrentState
            deltanet(m, il, h, ls.conv, ls.s)
        else
            attention(m, il, h, ls.k, ls.v, ls.window, ls.ik, st.pos, rope_pos)
        end
        hc_write!(r, mix, inj)
        h, inj = hc_read(m, r, "blk.$il.hc_ffn_")
        ffn = is_moe_layer(c, il) ? moe(m, il, h) : dense_ffn(m, il, h)
        hc_write!(r, ffn, inj)
    end
    st.pos += 1
    st.rope_pos = [rope_pos[1] + 1, rope_pos[1] + 1, rope_pos[1] + 1, rope_pos[1] + 1]
    h, _ = hc_read(m, r, "output_hc_"; with_inject=false)
    logits = mv(get_tensor(m.w, has_tensor(m.w, "output.weight") ? "output.weight" : "token_embd.weight"), h)
    return logits, r
end

function step_embed_plain(m::Model, st::State, x::Vector{Float32}, rope_pos::Vector{Int}, token::Integer)
    c = m.cfg
    kv_pos = st.pos
    hcur = copy(x)
    for il in 0:(c.n_layer - 1)
        ls = st.layers[il + 1]
        an = fvec(m, il, "attn_norm.weight", c.n_embd)
        h = Vector{Float32}(undef, c.n_embd)
        rms_norm!(h, hcur, an, c.eps)
        mix = if ls isa RecurrentState
            deltanet(m, il, h, ls.conv, ls.s)
        else
            attention(m, il, h, ls.k, ls.v, ls.window, ls.ik, kv_pos, rope_pos)
        end
        hcur .+= mix
        pn = fvec(m, il, "post_attention_norm.weight", c.n_embd)
        rms_norm!(h, hcur, pn, c.eps)
        ffn = is_moe_layer(c, il) ? moe(m, il, h) : dense_ffn(m, il, h)
        hcur .+= ffn
    end
    st.pos += 1
    st.rope_pos = [rope_pos[1] + 1, rope_pos[1] + 1, rope_pos[1] + 1, rope_pos[1] + 1]
    if has_tensor(m.w, "output_norm.weight")
        on = tensor_to_f32(get_tensor(m.w, "output_norm.weight"))
        h = Vector{Float32}(undef, c.n_embd)
        rms_norm!(h, hcur, on, c.eps)
    else
        h = hcur
    end
    logits = mv(get_tensor(m.w, has_tensor(m.w, "output.weight") ? "output.weight" : "token_embd.weight"), h)
    return logits, hcur
end

function step_embed_h(m::Model, st::State, x::Vector{Float32}, rope_pos::Vector{Int}, token::Integer)
    if m.cfg.hc_n > 0
        return step_embed_hc(m, st, x, rope_pos, token)
    end
    return step_embed_plain(m, st, x, rope_pos, token)
end

function step_h(m::Model, st::State, token::Integer)
    rope_pos = st.rope_pos
    x = embed(m, token)
    return step_embed_h(m, st, x, rope_pos, token)
end

function step!(m::Model, st::State, token::Integer)
    # Callers may retain every logits vector. Never expose a reused buffer here.
    use_decode_workspace(m) || return step_h(m, st, token)[1]
    return copy(decode_token!(m, st, token))
end

function prefill!(m::Model, st::State, tokens::AbstractVector{<:Integer}; on_token=nothing)
    lastlogits = Float32[]
    for t in tokens
        lastlogits = decode_token!(m, st, t)
        on_token === nothing || on_token(1)
    end
    return use_decode_workspace(m) ? copy(lastlogits) : lastlogits
end

# --- MTP draft head ---
mutable struct Mtp
    kv::AttnState
    pos::Int
end
function Mtp(c::ModelConfig; kv_precision::Symbol=:f32)
    Mtp(AttnState(KvBuf(kv_precision; hd=c.head_dim, nkv=c.n_head_kv), KvBuf(kv_precision; hd=c.head_dim, nkv=c.n_head_kv), Float32[], 0), 0)
end

function project_streams(m::Model, proj::Tensor, e::AbstractVector{Float32}, hn::AbstractVector{Float32})
    n = length(e)
    proj.cols == 2 * n || error("projection cols $(proj.cols) != $(2*n)")
    nstreams = length(hn) ÷ n
    out = Vector{Float32}(undef, nstreams * proj.rows)
    for s in 0:(nstreams - 1)
        inp = vcat(e, view(hn, (s * n + 1):((s + 1) * n)))
        y = mv(proj, inp)
        copyto!(out, s * proj.rows + 1, y, 1, proj.rows)
    end
    return out
end

function mtp_step_hc(m::Model, ms::Mtp, hid::AbstractVector{Float32}, token::Integer)
    c = m.cfg
    il = c.n_layer
    n = c.n_embd
    e = embed(m, token)
    enorm = fvec(m, il, "nextn.enorm.weight", n)
    rms_norm!(e, e, enorm, c.eps)
    hnormw = tensor_to_f32(layer_tensor(m.w, il, "nextn.hnorm.weight"))
    hn = Vector{Float32}(undef, length(hid))
    gnorm!(m, hid, hnormw, hn)
    proj = layer_tensor(m.w, il, "nextn.eh_proj.weight")
    r = project_streams(m, proj, e, hn)
    h, inj = hc_read(m, r, "blk.$il.hc_attn_"; with_inject=true)
    lskv = ms.kv
    mix = attention(m, il, h, lskv.k, lskv.v, lskv.window, lskv.ik, ms.pos, [ms.pos, ms.pos, ms.pos, ms.pos])
    hc_write!(r, mix, inj)
    h, inj = hc_read(m, r, "blk.$il.hc_ffn_"; with_inject=true)
    hc_write!(r, moe(m, il, h), inj)
    ms.pos += 1
    h, _ = hc_read(m, r, "blk.$il.nextn.hc_head_"; with_inject=false)
    logits = mv(get_tensor(m.w, "output.weight"), h)
    return logits, r
end

function mtp_step(m::Model, ms::Mtp, hid::AbstractVector{Float32}, token::Integer)
    c = m.cfg
    if c.hc_n > 0
        return mtp_step_hc(m, ms, hid, token)
    end
    error("non-hyper-connection MTP is only implemented for Qwen4 here")
end

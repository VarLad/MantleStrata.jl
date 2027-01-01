# Named tensor views over mmapped GGUFs, including Qwen4 merged-tensor splits.

struct Tensor
    ty::GgmlType
    cols::Int
    rows::Int
    scale::Float32
    g::GGUF
    file::Int             # 0-based file index inside g
    byteoff::Int          # 0-based absolute offset in file
    raw::Union{Nothing,Vector{UInt8}}
end

row_bytes(t::Tensor) = row_bytes(t.ty, t.cols)
tensor_nbytes(t::Tensor) = t.rows * row_bytes(t)

function tensor_ptr(t::Tensor)
    if t.raw !== nothing
        return pointer(t.raw) + t.byteoff
    end
    return raw_ptr(t.g, t.file, t.byteoff)
end

function tensor_row_ptr(t::Tensor, row::Integer) # 0-based row
    tensor_ptr(t) + Int(row) * row_bytes(t)
end

function tensor_row_bytes_view(t::Tensor, row::Integer)
    rb = row_bytes(t)
    unsafe_wrap(Array, tensor_row_ptr(t, row), rb; own = false)
end

function tensor_dequant_row!(t::Tensor, row::Integer, out::AbstractVector{Float32})
    rb = row_bytes(t)
    out === nothing && return out
    bytes = t.raw === nothing ? t.g.files[t.file + 1] : t.raw
    off = t.byteoff + Int(row) * rb
    src = view(bytes, off+1:off+rb)
    dequant_row!(t.ty, src, out)
    if t.scale != 1.0f0
        @inbounds for i in eachindex(out)
            out[i] *= t.scale
        end
    end
    return out
end

function tensor_row(t::Tensor, row::Integer)
    out = Vector{Float32}(undef, t.cols)
    tensor_dequant_row!(t, row, out)
end

function tensor_to_f32(t::Tensor)
    out = Vector{Float32}(undef, t.rows * t.cols)
    cols = t.cols
    for r in 0:(t.rows - 1)
        dst = view(out, (r * cols + 1):((r + 1) * cols))
        tensor_dequant_row!(t, r, dst)
    end
    out
end

function tensor_bytes_view(t::Tensor)
    n = tensor_nbytes(t)
    if t.raw !== nothing
        return unsafe_wrap(Array, tensor_ptr(t), n; own = false)
    end
    return unsafe_wrap(Array, tensor_ptr(t), n; own = false)
end

function tensor_expert(t::Tensor, e::Integer, n_expert::Integer)
    rpe = t.rows ÷ n_expert
    0 <= e < n_expert || error("expert $e out of range for $n_expert")
    rb = row_bytes(t)
    Tensor(t.ty, t.cols, rpe, t.scale, t.g, t.file, t.byteoff + Int(e) * rpe * rb, t.raw)
end

mutable struct Weights
    g::GGUF
    aux::Union{Nothing,GGUF}
    aliases::Vector{Tuple{String,String}}
    phys_layer::Vector{Int}
    built::Dict{String,Tensor}
    owned::Vector{Vector{UInt8}} # keep raw built byte buffers alive
end

function find_tensor_raw(g::GGUF, name::String, aliases::Vector{Tuple{String,String}})
    if haskey(g.tensors, name)
        return g.tensors[name], g
    end
    for (c, a) in aliases
        if endswith(name, c)
            p = name[1:end-length(c)]
            alt = p * a
            if haskey(g.tensors, alt)
                return g.tensors[alt], g
            end
        end
    end
    return nothing
end

function make_tensor(g::GGUF, ti::TensorInfo)
    ty = try
        ggmltype(Int(ti.ty))
    catch e
        error("tensor $(ti.name): $(sprint(showerror, e))")
    end
    cols = Int(ti.dims[1])
    rows = 1
    for i in 2:length(ti.dims)
        rows *= Int(ti.dims[i])
    end
    scale = 1.0f0
    if endswith(ti.name, ".weight")
        stem = ti.name[1:end-length(".weight")]
        skey = stem * ".scale"
        if haskey(g.tensors, skey)
            st = g.tensors[skey]
            if st.ty == 0 && prod(st.dims) == 1
                scale = reinterpret(Float32, raw_bytes(g, st)[1:4])[1]
            end
        end
    end
    Tensor(ty, cols, rows, scale, g, ti.file, abs_offset(g, ti), nothing)
end

function weights_new(g::GGUF, aux::Union{Nothing,GGUF}=nothing)
    c = config_from_gguf(g)
    w = Weights(g, aux, c.aliases, c.phys_layer, Dict{String,Tensor}(), Vector{Vector{UInt8}}())
    getany(name) = begin
        r = find_tensor_raw(g, name, w.aliases)
        if r === nothing && aux !== nothing
            r = find_tensor_raw(aux, name, w.aliases)
        end
        r === nothing ? nothing : make_tensor(r[2], r[1])
    end
    # Synthesize merged tensors, as in weights.rs / llama.cpp converters.
    for il in 0:(c.n_layer - 1)
        p = il < length(c.phys_layer) ? c.phys_layer[il + 1] : il
        p != il && continue
        blk = "blk.$il."
        t = getany(blk * "attn_qkv_gate.weight")
        if t !== nothing
            channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state
            t.rows == channels + c.ssm_d_inner ||
                error("blk.$il.attn_qkv_gate: $(t.rows) rows, expected $(channels + c.ssm_d_inner)")
            rb = row_bytes(t)
            split_at = channels * rb
            w.built[blk * "attn_qkv.weight"] = Tensor(t.ty, t.cols, channels, t.scale, t.g, t.file, t.byteoff, t.raw)
            w.built[blk * "attn_gate.weight"] = Tensor(t.ty, t.cols, c.ssm_d_inner, t.scale, t.g, t.file, t.byteoff + split_at, t.raw)
        end
        t = getany(blk * "ssm_beta_alpha.weight")
        if t !== nothing
            nv = c.ssm_dt_rank
            (nv > 0 && t.rows == 2 * nv) || error("blk.$il.ssm_beta_alpha: $(t.rows) rows for $nv")
            rb = row_bytes(t)
            split_at = nv * rb
            w.built[blk * "ssm_beta.weight"] = Tensor(t.ty, t.cols, nv, t.scale, t.g, t.file, t.byteoff, t.raw)
            w.built[blk * "ssm_alpha.weight"] = Tensor(t.ty, t.cols, nv, t.scale, t.g, t.file, t.byteoff + split_at, t.raw)
        else
            t = getany(blk * "ssm_ba.weight")
            if t !== nothing
                nk = c.ssm_n_group; nv = c.ssm_dt_rank
                rb = row_bytes(t)
                (nk > 0 && nv > 0 && nv % nk == 0 && t.rows == 2 * nv) ||
                    error("blk.$il.ssm_ba: $(t.rows) rows for group_count $nk, time_step_rank $nv")
                r = nv ÷ nk
                chunk = 2 * r * rb
                nbytes = length(t.raw !== nothing ? t.raw : unsafe_wrap(Array, tensor_ptr(t), t.rows * rb; own=false))
                src = t.raw !== nothing ? view(t.raw, (t.byteoff+1):(t.byteoff+t.rows*rb)) :
                      unsafe_wrap(Array, tensor_ptr(t), t.rows * rb; own=false)
                bbuf = UInt8[]; abuf = UInt8[]
                ngroups = nrow_blocks = t.rows ÷ (2 * r)
                sizehint!(bbuf, ngroups * r * rb); sizehint!(abuf, ngroups * r * rb)
                for grp in 0:(ngroups - 1)
                    base = grp * chunk
                    append!(bbuf, view(src, (base + 1):(base + r * rb)))
                    append!(abuf, view(src, (base + r * rb + 1):(base + 2 * r * rb)))
                end
                push!(w.owned, bbuf); push!(w.owned, abuf)
                w.built[blk * "ssm_beta.weight"] = Tensor(t.ty, t.cols, nv, t.scale, t.g, t.file, 0, bbuf)
                w.built[blk * "ssm_alpha.weight"] = Tensor(t.ty, t.cols, nv, t.scale, t.g, t.file, 0, abuf)
            end
        end
    end
    # Standalone MTP/draft GGUF in aux: map its block-0 / nextn tensors onto blk.{n_layer}.*
    if aux !== nothing
        nl = c.n_layer
        for (name, ti) in aux.tensors
            dst = if startswith(name, "blk.0.nextn.")
                "blk.$nl.nextn." * name[length("blk.0.nextn.")+1:end]
            elseif name == "blk.0.attn_norm.weight"
                "blk.$nl.nextn.enorm.weight"
            elseif name == "blk.0.attn_norm_2.weight"
                "blk.$nl.nextn.hnorm.weight"
            elseif name == "blk.0.ffn_norm.weight"
                "blk.$nl.post_attention_norm.weight"
            elseif startswith(name, "blk.0.")
                "blk.$nl." * name[length("blk.0.")+1:end]
            elseif name == "output_norm.weight"
                "blk.$nl.nextn.shared_head_norm.weight"
            else
                nothing
            end
            dst === nothing && continue
            haskey(w.built, dst) && continue
            try
                w.built[dst] = make_tensor(aux, ti)
            catch
            end
        end
    end
    # Qwen4 hyper-connection merged down/inject (target layers and the nextn block).
    n_blocks = c.n_layer + max(c.n_nextn, 1)
    for il in 0:(n_blocks - 1)
        for m in ("attn", "ffn")
            name = "blk.$il.hc_$(m)_down_inject.weight"
            t = getany(name)
            t === nothing && continue
            (c.hc_n > 0 && t.rows == c.hc_rank + c.hc_n) ||
                error("blk.$il.hc_$(m)_down_inject: $(t.rows) rows, expected $(c.hc_rank + c.hc_n)")
            rb = row_bytes(t)
            split_at = c.hc_rank * rb
            w.built["blk.$il.hc_$(m)_down.weight"] = Tensor(t.ty, t.cols, c.hc_rank, t.scale, t.g, t.file, t.byteoff, t.raw)
            w.built["blk.$il.hc_$(m)_inject.weight"] = Tensor(t.ty, t.cols, c.hc_n, t.scale, t.g, t.file, t.byteoff + split_at, t.raw)
        end
    end
    return w
end

has_tensor(w::Weights, name::String) = haskey(w.built, name) ||
    find_tensor_raw(w.g, name, w.aliases) !== nothing ||
    (w.aux !== nothing && find_tensor_raw(w.aux, name, w.aliases) !== nothing)

function get_tensor(w::Weights, name::String)
    haskey(w.built, name) && return w.built[name]
    r = find_tensor_raw(w.g, name, w.aliases)
    if r === nothing && w.aux !== nothing
        r = find_tensor_raw(w.aux, name, w.aliases)
    end
    r === nothing && error("missing tensor $name")
    ti, g = r
    return make_tensor(g, ti)
end

function layer_tensor(w::Weights, il::Integer, suffix::String)
    p = il < length(w.phys_layer) ? w.phys_layer[il + 1] : il
    if p != il && has_tensor(w, "blk.$il.$suffix")
        return get_tensor(w, "blk.$il.$suffix")
    end
    return get_tensor(w, "blk.$p.$suffix")
end

has_layer_tensor(w::Weights, il::Integer, suffix::String) =
    has_tensor(w, "blk.$il.$suffix") || has_tensor(w, "blk.$(get(w.phys_layer, il + 1, il)).$suffix")

function validate_weights(w::Weights, n_layer::Int)
    nextn = true
    for g in (w.g, w.aux)
        g === nothing && continue
        for t in values(g.tensors)
            t.name in ("d2t", "t2d") && continue
            try
                ggmltype(Int(t.ty))
            catch e
                # Unknown types in the nextn block are tolerated (load without MTP), as in weights.rs.
                il = nothing
                if startswith(t.name, "blk.")
                    parts = split(t.name, '.')
                    if length(parts) >= 2
                        il = tryparse(Int, parts[2])
                    end
                end
                if il !== nothing && il >= n_layer
                    nextn = false
                    continue
                end
                error("tensor $(t.name): $(sprint(showerror, e))")
            end
        end
    end
    return nextn
end

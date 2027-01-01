# The model owns the weights. Each decoding stream owns its mutable scratch.
using Polyester: @batch

# A group reads one KV head for several adjacent query heads. Decode a
# packed row into a private slice once per cell. Val(:store) selects this
# consumer at compile time in the same unpacker used by kdot and kaxpy!.
@inline function kv_accumulate!(v, i, x, s, ::Val{:store})
    v[i] = x
    return s
end

@inline packed_head(k) = k.precision in (:q4, :q5, :q2)

@inline function unpack_head!(row, data, off, mode)
    # Pass a lightweight view of the cache metadata. The parent KvBuf
    # remains outside the batch so Polyester never boxes a mutable capture.
    k = (hd=length(row), data8=data)
    if mode == 4
        kv_packed!(k, off, row, Val(:store), Val(:q4))
    elseif mode == 5
        kv_packed!(k, off, row, Val(:store), Val(:q5))
    else
        kv_packed!(k, off, row, Val(:store), Val(:q2))
    end
end

function attention_group!(out, scores, q, key_bytes, value_bytes, cells, window, hd, nh, nkv, scale, g, km, vm)
    n = length(cells)
    width = nh ÷ nkv
    heads = g*width:(g+1)*width-1
    # The tail follows all score columns. No two groups write the same
    # score, scratch row or output, even for sparse or wrapped cells.
    base = nh*n + g*hd
    row = view(scores, base+1:base+hd)
    for (ci, t) in enumerate(cells)
        off = (ring_slot(t, window)*nkv + g)*hd
        unpack_head!(row, key_bytes, off, km)
        for h in heads
            s = 0f0
            # Preserve the scalar order of the packed key reduction.
            @inbounds for i in 1:hd
                s += q[h*hd+i] * row[i]
            end
            scores[h*n+ci] = s * scale
        end
    end
    for h in heads
        softmax!(view(scores, h*n+1:(h+1)*n))
    end
    for (ci, t) in enumerate(cells)
        off = (ring_slot(t, window)*nkv + g)*hd
        unpack_head!(row, value_bytes, off, vm)
        for h in heads
            w = scores[h*n+ci]
            @inbounds for i in 1:hd
                out[h*hd+i] += w * row[i]
            end
        end
    end
    return nothing
end

@inline packed_bits(k) = k.precision === :q4 ? 4 : k.precision === :q5 ? 5 : 2

function grouped_attention!(out, scores, q, kc, vc, cells, window, hd, nh, nkv, scale, parallel)
    resize!(scores, nh*length(cells) + nkv*hd)
    key_bytes, value_bytes = kc.data8, vc.data8
    km, vm = packed_bits(kc), packed_bits(vc)
    if parallel
        @batch for j in 1:nkv
            attention_group!(out, scores, q, key_bytes, value_bytes, cells, window, hd, nh, nkv, scale, j-1, km, vm)
        end
    else
        for g in 0:nkv-1
            attention_group!(out, scores, q, key_bytes, value_bytes, cells, window, hd, nh, nkv, scale, g, km, vm)
        end
    end
    return out
end

# Reserve one score column per query and one decoded row per KV group.
# Models without grouped heads keep the original single score column.
score_capacity(c, context) = c.n_head > c.n_head_kv ?
    c.n_head*context + c.n_head_kv*c.head_dim : context

struct DecodeLayer
    attn_norm::Vector{Float32}
    ffn_norm::Vector{Float32}
    qnorm::Vector{Float32}
    knorm::Vector{Float32}
    q::Tensor
    k::Tensor
    v::Tensor
    output::Tensor
    gate::Tensor
    up::Tensor
    down::Tensor
end

function decode_layer(m, il)
    weight(s) = layer_tensor(m.w, il, s * ".weight")
    norm(s) = tensor_to_f32(weight(s))
    DecodeLayer(norm("attn_norm"), norm("post_attention_norm"),
        norm("attn_q_norm"), norm("attn_k_norm"), weight("attn_q"),
        weight("attn_k"), weight("attn_v"), weight("attn_output"),
        weight("ffn_gate"), weight("ffn_up"), weight("ffn_down"))
end

"""
    DecodeWorkspace(model; context=512)

Reusable dense Qwen3 CPU scratch. Reserve KV capacity with
`reserve_decode!(workspace, state)` before timing. A workspace must not be used
concurrently. `step!(workspace, state, token)` returns borrowed logits, valid
until the next call. The model-based overload still returns an owned vector.
"""
struct DecodeWorkspace <: AbstractDecodeWorkspace
    model::Model
    context::Int
    layers::Vector{DecodeLayer}
    embedding::Tensor
    head::Tensor
    norm::Vector{Float32}
    rows::Vector{Float32}
    residual::Vector{Float32}
    hidden::Vector{Float32}
    q::Vector{Float32}
    k::Vector{Float32}
    v::Vector{Float32}
    mixed::Vector{Float32}
    scores::Vector{Float32}
    gate::Vector{Float32}
    up::Vector{Float32}
    logits::Vector{Float32}
    cs::Vector{NTuple{2,Float32}}
end

function supports_workspace(c::ModelConfig)
    c.arch == "qwen3" && c.n_ff > 0 && c.hc_n == 0 && c.n_expert == 0 && !c.q_gate &&
        !c.attn_sinks && c.idx_top_k == 0 && c.mrope_sections === nothing &&
        !any(c.swa) && !any(==(:delta), c.layers)
end

function DecodeWorkspace(m::Model; context::Int=512)
    c = m.cfg
    supports_workspace(c) || throw(ArgumentError("expected dense Qwen3"))
    context > 0 || throw(ArgumentError("context must be positive"))
    layers = [decode_layer(m, il) for il in 0:c.n_layer-1]
    embedding = get_tensor(m.w, "token_embd.weight")
    head = has_tensor(m.w, "output.weight") ? get_tensor(m.w, "output.weight") : embedding
    norm = tensor_to_f32(get_tensor(m.w, "output_norm.weight"))
    n = c.n_embd
    nq = c.head_dim * c.n_head
    nk = c.head_dim * c.n_head_kv
    f = c.n_ff
    for l in layers
        length(l.qnorm) == length(l.knorm) == c.head_dim || error("invalid head norms")
        length(l.attn_norm) == length(l.ffn_norm) == n || error("invalid layer norms")
    end
    length(norm) == n && embedding.cols == n && embedding.rows >= c.n_vocab ||
        error("invalid embedding or output norm")
    buf(n) = Vector{Float32}(undef, n)
    rows = buf(max(n, nq, f) * Threads.nthreads())
    DecodeWorkspace(m, context, layers, embedding, head, norm, rows, buf(n), buf(n),
        buf(nq), buf(nk), buf(nk), buf(nq), sizehint!(Float32[], score_capacity(c, context)),
        buf(f), buf(f), buf(c.n_vocab), Vector{NTuple{2,Float32}}(undef, c.n_rot ÷ 2))
end

function reserve_decode!(ws::AbstractDecodeWorkspace, st::State)
    # Reserve capacity only. The logical length still tracks populated tokens,
    # including after a checkpoint restore or a partial QSA block.
    for layer in st.layers
        layer isa RecurrentState && continue
        ls = layer::AttnState
        sizehint!(ls.ik, cld(ws.context, QSA_POOL) * ws.model.cfg.idx_head_dim)
        for k in (ls.k, ls.v)
            n = ws.context * k.nkv
            if k.precision == :f16
                sizehint!(k.data16, n * k.hd)
            elseif k.precision == :f32
                sizehint!(k.data32, n * k.hd)
            else
                sizehint!(k.data8, n * cpu_kv_rowbytes(k.precision, k.hd))
            end
        end
    end
    return ws
end

# Match the four 4-lane accumulators of the ARM64 reference kernel. A
# different reduction tree can round a cached FP16 key to a different value.
@inline function decode_dot(rows, start, x, cols)
    @static if Sys.ARCH === :aarch64
        if cols % 16 == 0
            acc = ntuple(_ -> 0f0, Val(16))
            @inbounds for base in 0:16:cols-1
                acc = let prev = acc
                    ntuple(j -> @inbounds(muladd(rows[start+base+j], x[base+j], prev[j])), Val(16))
                end
            end
            return finish_decode_dot(acc)
        end
    end
    s = 0f0
    @inbounds @simd for i in 1:cols
        s += rows[start+i] * x[i]
    end
    return s
end

# Both ARM kernels must reduce once per row, including when a row spans
# several blocks. A partial sum per block changes Float32 rounding.
@inline function finish_decode_dot(a)
    v = ntuple(j -> (a[j]+a[j+4]) + (a[j+8]+a[j+12]), Val(4))
    return (v[1]+v[2]) + (v[3]+v[4])
end

# Each packed byte describes two weights 32 columns apart. Consume the
# low nibbles first, preserving the original per-lane FMA dependency chain.
# Keep the affine transform separate from the FMA to round as in the
# materialized Float32 row. This fast path assumes unit tensor scale.
@inline function q4k_lanes(acc, src, p, x, k, d, m, shift)
    ntuple(Val(16)) do i
        @inbounds q = (src[p+i] >> shift) & 0x0f
        w = d * Float32(UInt32(q)) - m
        @inbounds muladd(w, x[k+i], acc[i])
    end
end

# decode_mv! validates the input span and block alignment before launching
# workers. A Q4_K block holds 256 values in 144 bytes (16 header + 128 data).
@inline function q4k_dot(src, offset, x, bpr)
    acc = ntuple(_ -> 0f0, Val(16))
    @inbounds for b in 0:bpr-1
        bo = offset + 144*b
        d = gpu_f16(src[bo+1], src[bo+2])
        mn = gpu_f16(src[bo+3], src[bo+4])
        for j in 0:3
            s1, m1 = gpu_scale_min_k4(2*j, src, bo+4)
            s2, m2 = gpu_scale_min_k4(2*j+1, src, bo+4)
            lo, hi = d * Float32(s1), d * Float32(s2)
            a, z = mn * Float32(m1), mn * Float32(m2)
            p = bo + 16 + 32*j
            k = 256*b + 64*j
            acc = q4k_lanes(acc, src, p,    x, k,    lo, a, 0)
            acc = q4k_lanes(acc, src, p+16, x, k+16, lo, a, 0)
            acc = q4k_lanes(acc, src, p,    x, k+32, hi, z, 4)
            acc = q4k_lanes(acc, src, p+16, x, k+48, hi, z, 4)
        end
    end
    return finish_decode_dot(acc)
end

# Q5_K stores the fifth bit for all eight groups in a shared 32-byte
# plane. Pull the bit for this group into bit 4 before converting to
# Float32. Keep the minimum subtraction and tensor scaling separate so
# only the dot product contracts into an FMA, as in the staged decoder.
@inline function q5k_lanes(acc, src, p, h, x, k, d, m, scale, shift, bit)
    ntuple(Val(16)) do i
        @inbounds low = (src[p+i] >> shift) & 0x0f
        @inbounds high = ((src[h+i] >> bit) & 0x01) << 4
        w = (d * Float32(UInt32(low | high)) - m) * scale
        @inbounds muladd(w, x[k+i], acc[i])
    end
end

@inline function q5k_dot(src, offset, x, scale, bpr)
    acc = ntuple(_ -> 0f0, Val(16))
    @inbounds for b in 0:bpr-1
        # 16 bytes of scales/minima, 32 high bits bytes, 128 nibble bytes.
        bo = offset + 176*b
        d = gpu_f16(src[bo+1], src[bo+2])
        mn = gpu_f16(src[bo+3], src[bo+4])
        h = bo + 16
        for j in 0:3
            s1, m1 = gpu_scale_min_k4(2*j, src, bo+4)
            s2, m2 = gpu_scale_min_k4(2*j+1, src, bo+4)
            lo, hi = d * Float32(s1), d * Float32(s2)
            a, z = mn * Float32(m1), mn * Float32(m2)
            p = bo + 48 + 32*j
            k = 256*b + 64*j
            acc = q5k_lanes(acc, src, p,    h,    x, k,    lo, a, scale, 0, 2*j)
            acc = q5k_lanes(acc, src, p+16, h+16, x, k+16, lo, a, scale, 0, 2*j)
            acc = q5k_lanes(acc, src, p,    h,    x, k+32, hi, z, scale, 4, 2*j+1)
            acc = q5k_lanes(acc, src, p+16, h+16, x, k+48, hi, z, scale, 4, 2*j+1)
        end
    end
    return finish_decode_dot(acc)
end

# Q6_K has one signed scale per 16 weights. Widen before subtracting
# the zero point so codes below 32 cannot wrap in unsigned arithmetic.
@inline function q6k_lanes(acc, src, p, h, x, k, d, scale, shift, bit)
    ntuple(Val(16)) do i
        @inbounds low = (src[p+i] >> shift) & 0x0f
        @inbounds high = ((src[h+i] >> bit) & 0x03) << 4
        q = Int32(low | high) - Int32(32)
        w = (d * Float32(q)) * scale
        @inbounds muladd(w, x[k+i], acc[i])
    end
end

@inline function q6k_dot(src, offset, x, scale, bpr)
    acc = ntuple(_ -> 0f0, Val(16))
    @inbounds for b in 0:bpr-1
        # The block scale follows 128 low bytes, 64 high bytes and
        # 16 signed scales. Each half reuses its high bytes four times.
        bo = offset + 210*b
        d = gpu_f16(src[bo+209], src[bo+210])
        for n in 0:1
            h = bo + 128 + 32*n
            for j in 0:3
                p = bo + 64*n + 32*(j & 1)
                sc = bo + 192 + 8*n + 2*j
                k = 256*b + 128*n + 32*j
                d1 = d * Float32(reinterpret(Int8, src[sc+1]))
                d2 = d * Float32(reinterpret(Int8, src[sc+2]))
                # Walk consecutive columns, even though low bytes are
                # interleaved. This preserves all 16 accumulation chains.
                acc = q6k_lanes(acc, src, p,    h,    x, k,    d1, scale, 4*(j>>1), 2*j)
                acc = q6k_lanes(acc, src, p+16, h+16, x, k+16, d2, scale, 4*(j>>1), 2*j)
            end
        end
    end
    return finish_decode_dot(acc)
end

# Keep the numerical kernel independent of the scheduler. Each partition
# owns a disjoint output range and a private slice of the shared scratch.
@inline function decode_partition!(out, rows, src, offset, x, scale, be, bb, bpr, ty, j, workers)
    nr = length(out)
    cols = length(x)
    offset_row = (j-1)*cols
    for r in ((j-1)*nr ÷ workers):(j*nr ÷ workers - 1)
        @static if Sys.ARCH === :aarch64
            # Only ARM uses the matching 16-lane reduction. Non-unit Q4_K scales
            # need another multiply per weight and benchmark better staged.
            if ty isa Val{Int(Q4K)} && scale == 1f0
                out[r+1] = q4k_dot(src, offset + r*bpr*bb, x, bpr)
                continue
            elseif ty isa Val{Int(Q5K)}
                out[r+1] = q5k_dot(src, offset + r*bpr*bb, x, scale, bpr)
                continue
            elseif ty isa Val{Int(Q6K)}
                out[r+1] = q6k_dot(src, offset + r*bpr*bb, x, scale, bpr)
                continue
            end
        end
        for b in 0:bpr-1
            gpu_dequant_block!(rows, offset_row+b*be, ty, src, offset + (r*bpr+b)*bb,
                               scale, CPU_LUT_TABLES...)
        end
        out[r+1] = decode_dot(rows, offset_row, x, cols)
    end
    return nothing
end

# Partition by logical worker, not threadid(): a task may migrate. A row is
# consumed while still hot, so scratch scales with width, not matrix area.
function decode_rows!(out, rows, src, offset, x, scale, be, bb, bpr, ty::Union{Val,Int})
    workers = Threads.nthreads()
    cols = length(x)
    # Each worker needs one complete row before the unchecked block stores.
    length(rows) >= workers * cols || throw(DimensionMismatch())
    @batch for j in 1:workers
        decode_partition!(out, rows, src, offset, x, scale, be, bb, bpr, ty, j, workers)
    end
    return out
end

function decode_mv!(out, ws, t, x)
    t.cols == length(x) && t.rows == length(out) || throw(DimensionMismatch())
    bytes = t.raw === nothing ? t.g.files[t.file+1] : t.raw
    0 <= t.byteoff <= length(bytes) - tensor_nbytes(t) || error("truncated matrix")
    # Small routing and HC projections cost less than launching a worker team.
    # F32 needs no dequantization. Read its contiguous rows in place and keep
    # the same reduction tree as for the quantized projection kernels.
    if t.ty == F32 && t.scale == 1f0
        data = reinterpret(Float32, view(bytes, t.byteoff+1:t.byteoff+tensor_nbytes(t)))
        for r in eachindex(out)
            out[r] = decode_dot(data, (r-1)*t.cols, x, t.cols)
        end
        return out
    end
    be, bb, bpr = cpu_tensor_meta(t)
    # Dispatch the format once per matrix. Concrete Val arguments avoid boxing
    # a runtime type for each projection in the common quantizations.
    t.ty == Q4K  && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(Q4K)))
    t.ty == Q5_0 && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(Q5_0)))
    t.ty == Q5K  && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(Q5K)))
    t.ty == Q6K  && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(Q6K)))
    t.ty == Q8_0 && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(Q8_0)))
    t.ty == F32  && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(F32)))
    t.ty == F16  && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(F16)))
    t.ty == BF16 && return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Val(Int(BF16)))
    return decode_rows!(out, ws.rows, bytes, t.byteoff, x, t.scale, be, bb, bpr, Int(t.ty))
end

function step!(ws::DecodeWorkspace, st::State, token::Integer)
    m = ws.model
    c = m.cfg
    length(st.layers) == c.n_layer || throw(DimensionMismatch("state layer count"))
    length(ws.rows) >= Threads.nthreads() * max(c.n_embd, c.n_ff, c.n_head*c.head_dim) ||
        throw(ArgumentError("rebuild workspace after changing thread count"))
    x, h = ws.residual, ws.hidden
    tensor_dequant_row!(ws.embedding, clamp(Int(token), 0, c.n_vocab-1), x)
    for i in eachindex(ws.cs)
        theta = Float64(st.pos) * Float64(c.rope_base)^(-2.0 * (i-1) / c.n_rot)
        ws.cs[i] = (Float32(sin(theta)), Float32(cos(theta)))
    end
    for i in eachindex(ws.layers)
        l = ws.layers[i]
        ls = st.layers[i]::AttnState
        ls.k.hd == ls.v.hd == c.head_dim && ls.k.nkv == ls.v.nkv == c.n_head_kv ||
            throw(DimensionMismatch("state KV layout"))
        rms_norm!(h, x, l.attn_norm, c.eps)
        decode_mv!(ws.q, ws, l.q, h)
        decode_mv!(ws.k, ws, l.k, h)
        decode_mv!(ws.v, ws, l.v, h)
        attn_mix!(m, i-1, ws.q, ws.k, ws.v, ls.k, ls.v, ls.window,
                  0:st.pos, st.pos, st.rope_pos, ws)
        decode_mv!(h, ws, l.output, ws.mixed)
        x .+= h
        rms_norm!(h, x, l.ffn_norm, c.eps)
        decode_mv!(ws.gate, ws, l.gate, h)
        decode_mv!(ws.up, ws, l.up, h)
        ws.gate .= silu.(ws.gate) .* ws.up
        decode_mv!(h, ws, l.down, ws.gate)
        x .+= h
    end
    st.pos += 1
    fill!(st.rope_pos, st.rope_pos[1] + 1)
    rms_norm!(h, x, ws.norm, c.eps)
    return decode_mv!(ws.logits, ws, ws.head, h)
end

# Automatic dispatch is limited to the architecture validated against the
# reference reduction. Other platforms may explicitly opt into the workspace.
use_decode_workspace(m::Model) = Sys.ARCH === :aarch64 &&
    ((supports_workspace(m.cfg) && has_tensor(m.w, "output_norm.weight")) || supports_hybrid(m))

function decode_token!(m::Model, st::State, token::Integer)
    use_decode_workspace(m) || return step_h(m, st, token)[1]
    ws = st.workspace
    if supports_hybrid(m)
        if !(ws isa HybridWorkspace) || ws.model !== m
            ws = reserve_decode!(HybridWorkspace(m), st)
            st.workspace = ws
        end
        return step!(ws, st, token)
    end
    if !(ws isa DecodeWorkspace) || ws.model !== m
        ws = reserve_decode!(DecodeWorkspace(m), st)
        st.workspace = ws
    end
    return step!(ws, st, token)
end

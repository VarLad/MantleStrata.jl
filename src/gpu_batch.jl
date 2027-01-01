# Batched-chunk prefill for Qwen4 on CUDA (layer-major over a chunk of tokens).
@inline _bp_on() = get(ENV, "STRATA_PROF_BATCH", "0") == "1"
@inline _bp_sync(gm) = _bp_on() && Base.invokelatest(InferStrata.backend_synchronize, gm.ctxgpu.ops)
# Shares routed expert loads across all tokens of a chunk and batches linear
# projections through f32_matmul kernels after one dequantization per matrix chunk.

@kernel function dequant_rows_f16_kernel!(out, src, src_base::Int, rows::Int, cols::Int,
                                          ::Val{T}, be::Int, bb::Int, bpr::Int, scale::Float32,
                                          iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                          ksigns, kv4nl, tqlut) where T
    gi = @index(Global, NTuple)
    b = Int(gi[1]) - 1
    r = Int(gi[2]) - 1
    if b < bpr && r < rows
        gpu_dequant_block_f16!(out, r * cols + b * be, Val(T), src, src_base + r * bpr * bb + b * bb,
                               scale, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                               ksigns, kv4nl, tqlut)
    end
    return
end

@kernel function f32_to_f16_kernel!(dst, src, n::Int)
    i = Int(@index(Global))
    if i <= n
        @inbounds dst[i] = Float16(src[i])
    end
    return
end

@kernel function f32_to_f16_pad_kernel!(dst, src, cols::Int, nt::Int, npad::Int)
    i = Int(@index(Global))
    n = cols * nt
    if i <= n
        t = (i - 1) ÷ cols
        k = (i - 1) % cols
        @inbounds dst[t * cols + k + 1] = Float16(src[i])
    end
    return
end

@kernel function gather_f32_to_f16_kernel!(dst, src, idxs, idx_off::Int, cols::Int, m::Int)
    i = Int(@index(Global)) - 1
    if i < cols * m
        t = i ÷ cols
        c = i % cols
        tok = Int(idxs[idx_off + t + 1])
        @inbounds dst[i + 1] = Float16(src[tok * cols + c + 1])
    end
    return
end

function batch_ws!(gm::GPUModel, key::Symbol, ::Type{T}, n::Int) where T
    dev = gm.ctxgpu.dev
    a = get(gm.batch_cache, key, nothing)
    if a === nothing || length(a) < n
        a = Mantle.devicearray(dev, T, (n,))
        gm.batch_cache[key] = a
    end
    return a
end

function gpu_matmul_cublas!(out, gm::GPUModel, gt::GpuTensor, X, nt::Int;
                            idxs=nothing, idx_off::Int=0)
    rows = gt.rows; cols = gt.cols
    dev = gm.ctxgpu.dev
    if gt.f32direct
        Amat = reshape(gt.data, cols, rows)
        Bmat = reshape(X, cols, nt)
        Cmat = reshape(out, rows, nt)
        LinearAlgebra.mul!(Cmat, transpose(Amat), Bmat)
        return out
    end
    npad = ((nt + 15) ÷ 16) * 16
    mpad = ((rows + 15) ÷ 16) * 16
    wsA = batch_ws!(gm, :wsA_f16, Float16, rows * cols)
    wsB = batch_ws!(gm, :wsB_f16, Float16, cols * npad)
    wsC = batch_ws!(gm, :wsC_f16, Float32, rows * npad)
    tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
    dequant_rows_f16_kernel!(dev, 256)(wsA, gt.data, gt.byteoff, rows, cols,
        Val(Int(gt.ty)), gt.be, gt.bb, gt.bpr, gt.scale, tabs...; ndrange = (gt.bpr, rows))
    if idxs === nothing
        if npad == nt
            f32_to_f16_kernel!(dev, 256)(wsB, X, cols * nt; ndrange = cld(cols * nt, 256) * 256)
        else
            f32_to_f16_pad_kernel!(dev, 256)(wsB, X, cols, nt, npad; ndrange = cld(cols * nt, 256) * 256)
        end
    else
        gather_f32_to_f16_kernel!(dev, 256)(wsB, X, idxs, idx_off, cols, nt;
            ndrange = cld(cols * nt, 256) * 256)
    end
    # Cooperative-matrix path requires M,N,K multiples of 16. N is padded to a
    # multiple of 16 here so verifies/short prompts do not fall back to scalar GEMM.
    nrows = (rows % 16 == 0 && cols % 16 == 0) ? rows : 0
    if nrows > 0 && npad > 0 && Base.invokelatest(backend_matmul_f16!, gm.ctxgpu.ops,
                                                  wsC, wsA, wsB, rows, npad, cols) === true
        if npad == nt && length(out) == rows * nt
            copy_kernel!(dev, 256)(out, 0, wsC, 0, rows * nt; ndrange = rows * nt)
        else
            copy_kernel!(dev, 256)(out, 0, wsC, 0, rows * nt; ndrange = rows * nt)
        end
        return out
    end
    Amat = reshape(view(wsA, 1:(rows * cols)), cols, rows)
    Bmat = reshape(view(wsB, 1:(cols * npad)), cols, npad)
    Cmat = reshape(view(wsC, 1:(rows * npad)), rows, npad)
    LinearAlgebra.mul!(Cmat, transpose(Amat), Bmat)
    copy_kernel!(dev, 256)(out, 0, wsC, 0, rows * nt; ndrange = rows * nt)
    return out
end

function gpu_matmul_into!(out, gm::GPUModel, gt::GpuTensor, X, nt::Int;
                          idxs=nothing, idx_off::Int=0, out_nt::Int=nt)
    dev = gm.ctxgpu.dev
    rows = gt.rows; cols = gt.cols
    if nt >= 8 && (gt.f32direct || rows * cols <= 32_000_000)
        # Tensor-core / cuBLAS path for larger batches.
        return gpu_matmul_cublas!(out, gm, gt, X, nt; idxs=idxs, idx_off=idx_off)
    end
    if gt.f32direct
        W = gt.data
        if idxs === nothing
            gpu_launch!(dev, 128, f32_matmul_parallel_kernel!, out, W, X, cols, rows, nt, 0; ndrange = rows * nt * 128)
        else
            gpu_launch!(dev, 256, f32_matmul_idx_kernel!, out, W, X, idxs, idx_off, cols, rows, nt, 0;
                        ndrange = (rows, nt))
        end
        return out
    end
    if nt < 8
        # Small-batch verify/decode: avoid dequantizing the whole matrix to F16.
        tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
        use_idx = idxs !== nothing
        idx_arg = use_idx ? idxs : gm.dummy1
        if q8_gemv_supported(gt.ty) && cols % 256 == 0
            qs = batch_ws!(gm, :mm_qs, UInt8, cols * nt)
            qd = batch_ws!(gm, :mm_qd, Float32, (cols ÷ 32) * nt)
            gpu_launch!(dev, 256, quant_q8_rows_kernel!, qs, qd, X, cols, nt;
                ndrange = cld(nt * (cols ÷ 32), 256) * 256)
            bt = Symbol(gm.opts.backend)
            sbb = (256 ÷ gt.be) * gt.bb
            gpu_launch!(dev, 256, q8_matmul_grouped_kernel!, out, gt.data, gt.byteoff, qs, qd, idx_arg, idx_off,
                rows, cols, nt, rows, 0, use_idx, gt.bpr * gt.bb, sbb, gt.scale,
                Val(Int(gt.ty)), Val(bt), tabs...;
                ndrange = cld(rows * cld(nt, 8), 8) * 256)
        else
            gpu_launch!(dev, 32, fused_quant_matmul_kernel!, out, gt.data, gt.byteoff, X, idx_arg, idx_off,
                cols, rows, nt, rows, use_idx, gt.bpr, gt.bb, gt.be, gt.scale,
                Val(Int(gt.ty)), tabs...; ndrange = rows * nt * 32)
        end
        return out
    end
    tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
    maxrows = max(1, gm.scratch_len ÷ cols)
    start = 0
    while start < rows
        rchunk = min(maxrows, rows - start)
        dequant_rows_kernel!(dev, 256)(gm.scratch, gt.data, gt.byteoff, start, rchunk, cols,
            Val(Int(gt.ty)), gt.be, gt.bb, gt.bpr, gt.scale, tabs...; ndrange = (gt.bpr, rchunk))
        if idxs === nothing
            f32_matmul_kernel!(dev, 256)(out, gm.scratch, X, cols, rows, nt, start;
                                         ndrange = (rchunk, nt))
        else
            f32_matmul_idx_kernel!(dev, 256)(out, gm.scratch, X, idxs, idx_off, cols, rows, nt, start;
                                             ndrange = (rchunk, nt))
        end
        start += rchunk
    end
    return out
end

function gpu_matmul_new(gm::GPUModel, gt::GpuTensor, X, nt::Int;
                        idxs=nothing, idx_off::Int=0, out_nt::Int=nt)
    dev = gm.ctxgpu.dev
    out = Mantle.devicearray(dev, Float32, (max(1, gt.rows) * max(1, out_nt),))
    return gpu_matmul_into!(out, gm, gt, X, nt; idxs=idxs, idx_off=idx_off, out_nt=out_nt)
end

function batch_hc_read!(gm::GPUModel, R, prefix::String, T::Int; with_inject::Bool=true)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    n = c.n_embd; hc = c.hc_n; d = hc * n
    normw = gpu_vec_name(gm, prefix * "norm.weight")
    xn = gpu_f32_zeros(dev, d * T)
    gpu_launch!(dev, 128, rms_norm_rows_parallel_kernel!, xn, R, normw, hc * T, n, c.eps, hc; ndrange = hc * T * 128)
    lo = gpu_matmul_new(gm, gm.dense[prefix * "down.weight"], xn, T)
    gpu_launch!(dev, 256, hc_silu_kernel!, lo, 1.0f0 / hc, length(lo); ndrange = length(lo))
    up = gpu_matmul_new(gm, gm.dense[prefix * "up.weight"], lo, T)
    mixed = gpu_f32_zeros(dev, n * T)
    gpu_launch!(dev, 256, hc_mix_batch_kernel!, mixed, xn, up, n, hc, T; ndrange = n * T)
    inj = if with_inject && haskey(gm.dense, prefix * "inject.weight")
        gpu_matmul_new(gm, gm.dense[prefix * "inject.weight"], xn, T)
    else
        gpu_f32_zeros(dev, 0)
    end
    return mixed, inj
end

function batch_hc_write!(gm::GPUModel, R, out, inj, T::Int)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    length(inj) == 0 && return
    gpu_launch!(dev, 256, hc_write_batch_kernel!, R, out, inj, c.n_embd, c.hc_n, T; ndrange = c.n_embd * c.hc_n * T)
    return
end

function batch_ple_layer!(gm::GPUModel, il::Int, R, emb_b, st::GPUState, T::Int; snapshots=nothing)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    n = c.n_embd; hc = c.hc_n; d = hc * n
    if snapshots !== nothing
        r_tmp = gpu_f32_zeros(dev, d)
        e_tmp = gpu_f32_zeros(dev, n)
        for t in 0:(T - 1)
            copy_slice_kernel!(dev, 256)(r_tmp, 0, R, t * d, d; ndrange = d)
            copy_slice_kernel!(dev, 256)(e_tmp, 0, emb_b, t * n, n; ndrange = n)
            gpu_ple_layer!(gm, il, r_tmp, e_tmp, st.ple_hist)
            copy_slice_kernel!(dev, 256)(R, t * d, r_tmp, 0, d; ndrange = d)
            if t + 1 <= T - 1
                snapshots[t + 1].ple_hist = gpu_copy_array(dev, st.ple_hist)
            end
        end
        return
    end
    base = "blk.$il."
    key_b = gpu_matmul_new(gm, gm.dense[base * "ple_key.weight"], emb_b, T)
    value_b = gpu_matmul_new(gm, gm.dense[base * "ple_value.weight"], emb_b, T)
    kn = gpu_vec_layer(gm, il, "ple_norm_key.weight")
    qn = gpu_vec_layer(gm, il, "ple_norm_query.weight")
    cn = gpu_vec_layer(gm, il, "ple_norm_conv.weight")
    kw = gpu_vec_layer(gm, il, "ple_conv1d.weight")
    key_n = gpu_f32_zeros(dev, d * T)
    query_n = gpu_f32_zeros(dev, d * T)
    rms_norm_rows_parallel_kernel!(dev, 128)(key_n, key_b, kn, hc * T, n, c.eps, hc; ndrange = (hc * T) * 128)
    rms_norm_rows_parallel_kernel!(dev, 128)(query_n, R, qn, hc * T, n, c.eps, hc; ndrange = (hc * T) * 128)
    gated = gpu_f32_zeros(dev, d * T)
    ple_gate_batch_kernel!(dev, 256)(gated, key_n, query_n, value_b, n, hc, T; ndrange = hc * T)
    norm = gpu_f32_zeros(dev, d * T)
    rms_norm_rows_parallel_kernel!(dev, 128)(norm, gated, cn, hc * T, n, c.eps, hc; ndrange = (hc * T) * 128)
    ple_conv_batch_kernel!(dev, 256)(R, gated, norm, kw, st.ple_hist, d, n, T; ndrange = d)
    return
end

function batch_deltanet!(gm::GPUModel, il::Int, ls::GpuRecurrentState, H_b, T::Int; snapshots=nothing)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    _dbg0 = get(ENV, "STRATA_DBG_DELTA", "0") == "1" ? time_ns() : 0
    n = c.n_embd
    dk = c.ssm_d_state; nk = c.ssm_n_group; nv = c.ssm_dt_rank
    dv = ssm_dv(c); channels = c.ssm_d_inner + 2 * nk * dk; kw = c.ssm_conv
    qkv_b = gpu_matmul_new(gm, gm.dense[base * "attn_qkv.weight"], H_b, T)
    z_b = gpu_matmul_new(gm, gm.dense[base * "attn_gate.weight"], H_b, T)
    beta_b = gpu_matmul_new(gm, gm.dense[base * "ssm_beta.weight"], H_b, T)
    alpha_b = gpu_matmul_new(gm, gm.dense[base * "ssm_alpha.weight"], H_b, T)
    zrows = length(z_b) ÷ T
    y_b = gpu_f32_zeros(dev, channels * T)
    beta_g_b = gpu_f32_zeros(dev, nv * T)
    decay_g_b = gpu_f32_zeros(dev, nv * T)
    o_b = gpu_f32_zeros(dev, c.ssm_d_inner * T)
    wconv = gpu_vec_layer(gm, il, "ssm_conv1d.weight")
    dt_bias = gpu_vec_layer(gm, il, "ssm_dt.bias")
    av = gpu_vec_layer(gm, il, "ssm_a")
    scale = 1.0f0 / sqrt(Float32(dk))
    normw = gpu_vec_layer(gm, il, "ssm_norm.weight")
    if snapshots === nothing
        _dt = get(ENV, "STRATA_DBG_DELTA", "0") == "1"
        _d0 = _dt ? time_ns() : 0
        conv_silu_batch_kernel!(dev, 256)(qkv_b, ls.conv, wconv, y_b, channels, kw, T; ndrange = channels)
        l2_norm_heads_batch_t_kernel!(dev, 256)(y_b, dk, 2 * nk, c.eps, T, channels; ndrange = (2 * nk, T))
        _d1 = _dt ? time_ns() : 0
        ssm_gates_batch_kernel!(dev, 256)(beta_g_b, decay_g_b, beta_b, alpha_b, dt_bias, av, nv, T;
            ndrange = T * nv)
        deltanet_update_batch_kernel!(dev, 256)(o_b, ls.s, beta_g_b, decay_g_b, y_b, nk, nv, dv, dk,
            c.k_interleave, scale, channels, c.ssm_d_inner, T; ndrange = (nv, dv))
        norm_gate_batch_kernel!(dev, 256)(o_b, o_b, normw, z_b, dv, nv, c.eps, c.arch == "qwen4exp",
            zrows, T, c.ssm_d_inner; ndrange = T * nv)
        _d2 = _dt ? time_ns() : 0
        _dt && println(stderr, "delta il=$il premat=", round((_d0-_dbg0)/1e6,digits=2),
            " conv=", round((_d1-_d0)/1e6,digits=2), " ssmk=", round((_d2-_d1)/1e6,digits=2))
    else
        for t in 0:(T - 1)
            gpu_launch!(dev, 256, conv_silu_kernel!, qkv_b, ls.conv, wconv, y_b, channels, kw, 0, c.eps,
                t * channels, t * channels; ndrange = channels)
            gpu_launch!(dev, 128, l2_norm_heads_parallel_kernel!, y_b, dk, 2 * nk, c.eps, t * channels;
                ndrange = 2 * nk * 128)
            gpu_launch!(dev, 256, ssm_gates_kernel!, beta_g_b, decay_g_b, beta_b, alpha_b, dt_bias, av, nv,
                t * nv, t * nv, t * nv; ndrange = nv)
            gpu_launch!(dev, 128, deltanet_update_parallel_kernel!, o_b, ls.s, beta_g_b, decay_g_b, y_b, nk, nv, dv, dk,
                c.k_interleave, scale, 0, t * nv, t * channels, t * c.ssm_d_inner;
                ndrange = nv * dv * 128)
            gpu_launch!(dev, 128, norm_gate_parallel_kernel!, o_b, o_b, normw, z_b, dv, nv, c.eps, c.arch == "qwen4exp",
                t * c.ssm_d_inner, t * zrows, t * c.ssm_d_inner; ndrange = nv * 128)
            if snapshots !== nothing && t + 1 <= T - 1
                snapshots[t + 1].layers[il + 1] = (conv = gpu_copy_array(dev, ls.conv), s = gpu_copy_array(dev, ls.s))
            end
        end
    end
    _dm = get(ENV, "STRATA_DBG_DELTA", "0") == "1" ? time_ns() : 0
    _res = gpu_matmul_new(gm, gm.dense[base * "ssm_out.weight"], o_b, T)
    if get(ENV, "STRATA_DBG_DELTA", "0") == "1"
        println(stderr, "  delta il=$il outmat=", round((time_ns()-_dm)/1e6,digits=2), " total=", round((time_ns()-_dbg0)/1e6,digits=2))
    end
    return _res
end

function gpu_copy_slice(dev, src, off::Int, n::Int)
    dst = Mantle.devicearray(dev, Float32, (n,))
    copy_slice_kernel!(dev, 256)(dst, 0, src, off, n; ndrange = n)
    return dst
end

function batch_attention_graph!(gm::GPUModel, il::Int, hs::GpuAttnState, H_b, pos0::Int, T::Int,
                                posbuf; snapshots=nothing)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    nh = c.n_head; nkv = c.n_head_kv; hd = c.head_dim
    qs = c.q_gate ? 2 * hd : hd
    qcols = qs * nh
    kcols = nkv * hd
    vcols = nkv * hd
    qdim = nh * hd
    Qraw = gpu_matmul_new(gm, gm.dense[base * "attn_q.weight"], H_b, T)
    Kraw = gpu_matmul_new(gm, gm.dense[base * "attn_k.weight"], H_b, T)
    Vb = gpu_matmul_new(gm, gm.dense[base * "attn_v.weight"], H_b, T)
    qsa_active = c.idx_top_k > 0 && il < c.n_layer && has_layer_tensor(gm.m.w, il, "indexer.k_proj.weight")
    raw_b = if qsa_active
        gpu_matmul_new(gm, gm.dense[base * "indexer.k_proj.weight"], H_b, T)
    else
        nothing
    end
    att_b = gpu_f32_zeros(dev, qdim * T)
    qn = gpu_vec_layer(gm, il, "attn_q_norm.weight")
    kn = gpu_vec_layer(gm, il, "attn_k_norm.weight")
    qbuf = gpu_f32_zeros(dev, qdim)
    kbuf = gpu_f32_zeros(dev, nkv * hd)
    cells_gpu = get!(gm.small, "__cells", Mantle.devicearray(dev, collect(Int32, 0:(max(gm.ctx, c.idx_top_k) + 8))))
    sink = c.attn_sinks ? gpu_vec_layer(gm, il, "attn_sinks.weight") : gm.dummy1
    use_rope = il < length(c.rope_layer) ? c.rope_layer[il + 1] : true
    scales = 1.0f0 / sqrt(Float32(hd))
    bt = Symbol(gm.opts.backend)
    b0 = pos0 ÷ 4; b1 = (pos0 + T - 1) ÷ 4
    poff = b0 * c.idx_head_dim; plen = (b1 - b0 + 1) * c.idx_head_dim
    pool_snaps = (snapshots !== nothing && qsa_active) ? [gpu_f32_zeros(dev, plen) for _ in 1:(T - 1)] : nothing
    for t in 0:(T - 1)
        pos = pos0 + t
        gpu_launch!(dev, 128, rms_norm_strided_parallel_kernel!, qbuf, Qraw, t * qcols, qs, qn, nh, hd, c.eps, 1; ndrange = nh * 128)
        gpu_launch!(dev, 128, rms_norm_strided_parallel_kernel!, kbuf, Kraw, t * kcols, hd, kn, nkv, hd, c.eps, 1; ndrange = nkv * 128)
        if use_rope
            if c.mrope_sections !== nothing
                s0, s1, s2, s3 = c.mrope_sections
                gpu_launch!(dev, 256, rope_heads_mrope_pos_kernel!, qbuf, hd, nh, c.n_rot, c.rope_base, posbuf, t, s0, s1, s2, s3; ndrange = (nh, c.n_rot ÷ 2))
                gpu_launch!(dev, 256, rope_heads_mrope_pos_kernel!, kbuf, hd, nkv, c.n_rot, c.rope_base, posbuf, t, s0, s1, s2, s3; ndrange = (nkv, c.n_rot ÷ 2))
            else
                gpu_launch!(dev, 256, rope_heads_pos_kernel!, qbuf, hd, nh, c.n_rot, c.rope_base, posbuf, t, 0; ndrange = (nh, c.n_rot ÷ 2))
                gpu_launch!(dev, 256, rope_heads_pos_kernel!, kbuf, hd, nkv, c.n_rot, c.rope_base, posbuf, t, 0; ndrange = (nkv, c.n_rot ÷ 2))
            end
        end
        mk = hs.k_mode; mv = hs.v_mode
        if mk == 0 || mk == 1
            gpu_launch!(dev, 256, kv_write_float_one_pos_kernel!, hs.k, kbuf, posbuf, t, nkv, hd, mk, 0; ndrange = nkv * hd)
        elseif mk == 2
            gpu_launch!(dev, 256, kv_write_q8_pos_kernel!, hs.k, kbuf, posbuf, t, nkv, hd, nkv * (hd ÷ 32), 0; ndrange = nkv * (hd ÷ 32))
        elseif mk == 3
            gpu_launch!(dev, 256, kv_write_q4_pos_kernel!, hs.k, kbuf, posbuf, t, nkv, hd, nkv * (hd ÷ 32), 0; ndrange = nkv * (hd ÷ 32))
        end
        if mv == 0 || mv == 1
            gpu_launch!(dev, 256, kv_write_float_one_pos_kernel!, hs.v, Vb, posbuf, t, nkv, hd, mv, t * vcols; ndrange = nkv * hd)
        elseif mv == 2
            gpu_launch!(dev, 256, kv_write_q8_pos_kernel!, hs.v, Vb, posbuf, t, nkv, hd, nkv * (hd ÷ 32), t * vcols; ndrange = nkv * (hd ÷ 32))
        elseif mv == 3
            gpu_launch!(dev, 256, kv_write_q4_pos_kernel!, hs.v, Vb, posbuf, t, nkv, hd, nkv * (hd ÷ 32), t * vcols; ndrange = nkv * (hd ÷ 32))
        end
        if qsa_active
            d = c.idx_head_dim
            gpu_launch!(dev, 256, qsa_pool_add_pos_kernel!, hs.pool, raw_b, posbuf, t, d, t * d; ndrange = d)
            if mod(pos + 1, QSA_POOL) == 0
                normw = gpu_vec_layer(gm, il, "indexer.k_norm.weight")
                gpu_launch!(dev, 1, qsa_finish_pos_kernel!, hs.pool, posbuf, t, d, c.n_rot, c.rope_base, c.eps, normw; ndrange = 1)
            end
        end
        qgate_arg = c.q_gate ? Qraw : gm.dummy1
        gpu_launch!(dev, 256, attention_decode_block_pos_kernel!, att_b, qbuf, hs.k, hs.v, cells_gpu,
            posbuf, t, nh, nkv, hd, scales, 0, Val(hs.k_mode), Val(hs.v_mode), Val(bt), sink,
            c.attn_sinks, qgate_arg, c.q_gate, t * qcols, t * qdim; ndrange = nh * 256)
        if snapshots !== nothing && t + 1 <= T - 1
            if qsa_active && length(hs.pool) > 1
                dest = pool_snaps[t + 1]
                gpu_launch!(dev, 256, copy_slice_kernel!, dest, 0, hs.pool, poff, plen; ndrange = plen)
                snapshots[t + 1].layers[il + 1] = (pool_slice = dest, poff = poff, plen = plen, pool = nothing)
            else
                snapshots[t + 1].layers[il + 1] = (pool = nothing,)
            end
        end
    end
    return gpu_matmul_new(gm, gm.dense[base * "attn_output.weight"], att_b, T)
end

function batch_attention!(gm::GPUModel, il::Int, hs::GpuAttnState, H_b, pos0::Int, T::Int; snapshots=nothing)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    nh = c.n_head; nkv = c.n_head_kv; hd = c.head_dim
    qs = c.q_gate ? 2 * hd : hd
    qcols = qs * nh
    kcols = nkv * hd
    vcols = nkv * hd
    qdim = nh * hd
    Qraw = gpu_matmul_new(gm, gm.dense[base * "attn_q.weight"], H_b, T)
    Kraw = gpu_matmul_new(gm, gm.dense[base * "attn_k.weight"], H_b, T)
    Vb = gpu_matmul_new(gm, gm.dense[base * "attn_v.weight"], H_b, T)
    qsa_active = c.idx_top_k > 0 && il < c.n_layer && has_layer_tensor(gm.m.w, il, "indexer.k_proj.weight")
    raw_b = if qsa_active
        gpu_matmul_new(gm, gm.dense[base * "indexer.k_proj.weight"], H_b, T)
    else
        nothing
    end
    att_b = gpu_f32_zeros(dev, qdim * T)
    qn = gpu_vec_layer(gm, il, "attn_q_norm.weight")
    kn = gpu_vec_layer(gm, il, "attn_k_norm.weight")
    qbuf = gpu_f32_zeros(dev, qdim)
    kbuf = gpu_f32_zeros(dev, nkv * hd)
    cells_gpu = get!(gm.small, "__cells", Mantle.devicearray(dev, collect(Int32, 0:(max(gm.ctx, c.idx_top_k) + 8))))
    sink = c.attn_sinks ? gpu_vec_layer(gm, il, "attn_sinks.weight") : gm.dummy1
    use_rope = il < length(c.rope_layer) ? c.rope_layer[il + 1] : true
    scales = 1.0f0 / sqrt(Float32(hd))
    bt = Symbol(gm.opts.backend)
    fast = snapshots === nothing && hs.window == 0
    Q_b = fast ? gpu_f32_zeros(dev, qdim * T) : nothing
    for t in 0:(T - 1)
        pos = pos0 + t
        rms_norm_strided_parallel_kernel!(dev, 128)(qbuf, Qraw, t * qcols, qs, qn, nh, hd, c.eps, 1; ndrange = (nh) * 128)
        rms_norm_strided_parallel_kernel!(dev, 128)(kbuf, Kraw, t * kcols, hd, kn, nkv, hd, c.eps, 1; ndrange = (nkv) * 128)
        if use_rope
            if c.mrope_sections !== nothing
                s0, s1, s2, s3 = c.mrope_sections
                rp = [pos, pos, pos, pos]
                rope_heads_mrope_kernel!(dev, 256)(qbuf, hd, nh, c.n_rot, c.rope_base,
                    rp[1], rp[2], rp[3], rp[4], s0, s1, s2, s3; ndrange = (nh, c.n_rot ÷ 2))
                rope_heads_mrope_kernel!(dev, 256)(kbuf, hd, nkv, c.n_rot, c.rope_base,
                    rp[1], rp[2], rp[3], rp[4], s0, s1, s2, s3; ndrange = (nkv, c.n_rot ÷ 2))
            else
                rope_heads_kernel!(dev, 256)(qbuf, hd, nh, c.n_rot, c.rope_base, pos, 0;
                    ndrange = (nh, c.n_rot ÷ 2))
                rope_heads_kernel!(dev, 256)(kbuf, hd, nkv, c.n_rot, c.rope_base, pos, 0;
                    ndrange = (nkv, c.n_rot ÷ 2))
            end
        end
        gpu_kv_write!(gm, hs, kbuf, Vb, pos; k_off = 0, v_off = t * vcols)
        if qsa_active
            d = c.idx_head_dim
            qsa_pool_add_kernel!(dev, 256)(hs.pool, raw_b, pos, d, t * d; ndrange = d)
            if mod(pos + 1, QSA_POOL) == 0
                normw = gpu_vec_layer(gm, il, "indexer.k_norm.weight")
                block_start = pos + 1 - QSA_POOL
                qsa_finish_kernel!(dev, 1)(hs.pool, block_start, d, c.n_rot, c.rope_base, c.eps, normw; ndrange = 1)
            end
        end
        if fast
            copy_slice_kernel!(dev, 256)(Q_b, t * qdim, qbuf, 0, qdim; ndrange = qdim)
        else
            ncells = pos + 1
            qgate_arg = c.q_gate ? Qraw : gm.dummy1
            attention_decode_block_kernel!(dev, 256)(att_b, qbuf, hs.k, hs.v, cells_gpu, ncells, nh, nkv, hd,
                scales, hs.window, Val(hs.k_mode), Val(hs.v_mode), Val(bt), sink, c.attn_sinks,
                qgate_arg, c.q_gate, t * qcols, t * qdim; ndrange = nh * 256)
            if snapshots !== nothing && t + 1 <= T - 1
                if qsa_active && length(hs.pool) > 1
                    b0 = pos0 ÷ 4; b1 = (pos0 + T - 1) ÷ 4
                    poff = b0 * c.idx_head_dim; plen = (b1 - b0 + 1) * c.idx_head_dim
                    pl = gpu_copy_slice(dev, hs.pool, poff, plen)
                    snapshots[t + 1].layers[il + 1] = (pool_slice = pl, poff = poff, plen = plen, pool = nothing)
                else
                    snapshots[t + 1].layers[il + 1] = (pool = nothing,)
                end
            end
        end
    end
    if fast
        qgate_arg = c.q_gate ? Qraw : gm.dummy1
        attention_prefill_dense_kernel!(dev, 256)(att_b, Q_b, hs.k, hs.v, qgate_arg, pos0, T, nh, nkv, hd,
            scales, Val(hs.k_mode), Val(hs.v_mode), Val(bt), sink, c.attn_sinks, c.q_gate;
            ndrange = T * nh * 256)
    end
    return gpu_matmul_new(gm, gm.dense[base * "attn_output.weight"], att_b, T)
end

function batch_dense_ffn!(gm::GPUModel, il::Int, H_b, T::Int)
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    gate = gpu_matmul_new(gm, gm.dense[base * "ffn_gate.weight"], H_b, T)
    up = gpu_matmul_new(gm, gm.dense[base * "ffn_up.weight"], H_b, T)
    silu_mul_kernel!(dev, 256)(gate, up, length(gate); ndrange = length(gate))
    return gpu_matmul_new(gm, gm.dense[base * "ffn_down.weight"], gate, T)
end

mutable struct MoeAsyncBuf
    ids::Any
    wts::Any
    hbuf::Any
    ybuf::Any
    routes::Any
    done::Any
    idsp::Ptr{Int32}
    wtsp::Ptr{Float32}
    hp::Ptr{Float32}
    yp::Ptr{Float32}
    routep::Ptr{Int32}
    donep::Ptr{Int32}
    seq::Int
end

function get_moe_async_buf(gm::GPUModel, il::Int, T::Int, m::Int, n::Int)
    d = get!(gm.small, "__moe_async", Dict{Tuple{Int,Int},MoeAsyncBuf}())
    key = (T, il)
    b = get(d, key, nothing)
    if b === nothing || length(b.ids) < m || length(b.hbuf) < n * T
        ops = gm.ctxgpu.ops
        ids = Base.invokelatest(backend_unified_array, ops, Int32, m)
        wts = Base.invokelatest(backend_unified_array, ops, Float32, m)
        hb = Base.invokelatest(backend_unified_array, ops, Float32, n * T)
        yb = Base.invokelatest(backend_unified_array, ops, Float32, n * T)
        fl = Base.invokelatest(backend_unified_array, ops, Int32, 1)
        done = Base.invokelatest(backend_unified_array, ops, Int32, 1)
        (ids === nothing || wts === nothing || hb === nothing || yb === nothing ||
         fl === nothing || done === nothing) && return nothing
        idsp = Base.invokelatest(backend_unified_ptr, ops, ids)
        wtsp = Base.invokelatest(backend_unified_ptr, ops, wts)
        hp = Base.invokelatest(backend_unified_ptr, ops, hb)
        yp = Base.invokelatest(backend_unified_ptr, ops, yb)
        routep = Base.invokelatest(backend_unified_ptr, ops, fl)
        donep = Base.invokelatest(backend_unified_ptr, ops, done)
        unsafe_store!(routep, Int32(0))
        unsafe_store!(donep, Int32(0))
        b = MoeAsyncBuf(ids, wts, hb, yb, fl, done, idsp, wtsp, hp, yp, routep, donep, 0)
        d[key] = b
    end
    return b
end

function get_cpu_worker!(gm::GPUModel)
    w = get(gm.small, "__cpu_worker", nothing)
    w !== nothing && return w
    ch = Channel{Any}(Inf)
    task = Threads.@spawn begin
        while true
            job = try take!(ch) catch; break end
            job === nothing && break
            run_cpu_moe_job!(gm, job)
        end
    end
    w = (chan = ch, task = task)
    gm.small["__cpu_worker"] = w
    return w
end

function run_cpu_moe_job!(gm::GPUModel, job)
    il, T, m, k, ne, seq, abuf = job
    c = gm.m.cfg; n = c.n_embd
    # Wait until the GPU router/top-k pass of this layer has published the routes.
    rp = abuf.routep
    while Int(unsafe_load(rp)) < seq
        ccall(:sched_yield, Cint, ())
    end
    ids_h = Vector{Int32}(undef, m)
    wts_h = Vector{Float32}(undef, m)
    GC.@preserve ids_h wts_h begin
        unsafe_copyto!(pointer(ids_h), abuf.idsp, m)
        unsafe_copyto!(pointer(wts_h), abuf.wtsp, m)
    end
    table_h = gm.expert_table_host
    hits = 0; misses = 0
    cpu_routes = Tuple{Int,Int,Float32}[]
    tail_rank = gm.opts.tail_skip
    for t in 0:(T - 1)
        top = Int[Int(ids_h[t * k + j + 1]) for j in 0:(k - 1)]
        record_route!(gm, il, top)
        for j in 0:(k - 1)
            idx = t * k + j + 1
            e = Int(ids_h[idx]); wt = Float32(wts_h[idx])
            slot = (e >= 0 && e < ne) ? Int(table_h[il * ne + e + 1]) : 0
            if slot > 0
                hits += 1
            else
                misses += 1
                if tail_rank > 0 && j >= tail_rank
                    gm.expert_tail_picks += 1
                    gm.expert_tail_dropped += 1
                    continue
                end
                tail_rank > 0 && (gm.expert_tail_picks += 1)
                push!(cpu_routes, (e, t, wt))
            end
        end
    end
    gm.expert_hits += hits
    gm.expert_misses += misses
    acc = if isempty(cpu_routes)
        zeros(Float32, n * T)
    else
        h_host = Vector{Float32}(undef, n * T)
        GC.@preserve h_host unsafe_copyto!(pointer(h_host), abuf.hp, n * T)
        cpu_moe_forward!(gm, il, h_host, cpu_routes, T)
    end
    GC.@preserve acc unsafe_copyto!(abuf.yp, pointer(acc), n * T)
    unsafe_store!(abuf.donep, Int32(seq))
    return
end

function gpu_moe_fast_decode!(gm::GPUModel, il::Int, H_b, T::Int)
    c = gm.m.cfg
    w = gm.m.w
    ne = max(c.n_expert, 1)
    k = c.n_expert_used
    (ne <= 256 && k <= 8) || return nothing
    get(ENV, "STRATA_STAGE_DECODE", "0") == "1" && return nothing
    gm.opts.host_share > 0 && return nothing
    has_layer_tensor(w, il, "ffn_gate_exps.weight") || return nothing
    tg0 = tensor_expert(layer_tensor(w, il, "ffn_gate_exps.weight"), 0, ne)
    ut0 = tensor_expert(layer_tensor(w, il, "ffn_up_exps.weight"), 0, ne)
    td0 = tensor_expert(layer_tensor(w, il, "ffn_down_exps.weight"), 0, ne)
    (q8_gemv_supported(tg0.ty) && q8_gemv_supported(ut0.ty) && q8_gemv_supported(td0.ty) &&
     tg0.ty == ut0.ty && tg0.cols % 256 == 0 && tg0.rows % 256 == 0 &&
     td0.cols % 256 == 0 && td0.cols == tg0.rows && td0.rows == c.n_embd &&
     ut0.cols == tg0.cols && ut0.rows == tg0.rows) || return nothing
    dev = gm.ctxgpu.dev
    ops = gm.ctxgpu.ops
    n = c.n_embd
    base = "blk.$il."
    _ps = get(ENV, "STRATA_PROF_STEP", "0") == "1"
    _tf0 = _ps ? time_ns() : 0
    router = gm.dense[base * "ffn_gate_inp.weight"]
    use_graph = Base.invokelatest(backend_graph_available, ops) && router.f32direct &&
                Base.find_package("Mantle") !== nothing
    # Pipelined GPU/CPU expert split: main thread queues GPU work, a dedicated worker
    # computes missed experts from the host-visible mailbox while the GPU waits in
    # the layer combine for the worker's done flag. (Large models only; small test
    # models use the synchronous path below.)
    if use_graph && c.n_vocab > 65536
        abuf = get_moe_async_buf(gm, il, T, T * k, n)
        if abuf !== nothing
            hb = batch_ws!(gm, Symbol("moe_h_$(T)"), Float32, n * T)
            copy_kernel!(dev, 256)(hb, 0, H_b, 0, n * T; ndrange = n * T)
            rl_buf = batch_ws!(gm, Symbol("moe_rl_$(T)"), Float32, T * ne)
            ids_dev = abuf.ids; wts_dev = abuf.wts
            abuf.seq += 1
            seq = abuf.seq
            Base.invokelatest(backend_graph_run!, ops, (gm, :moeA_pipe, il, T), g -> begin
                Mantle.dispatch!(g, copy_kernel!, (abuf.hbuf, 0, hb, 0, n * T), n * T; group = 256, name = "moe hcopy")
                Mantle.dispatch!(g, f32_matmul_parallel_kernel!, (rl_buf, router.data, hb, n, ne, T, 0),
                    ne * T * 128; group = 128, name = "moe router")
                Mantle.dispatch!(g, moe_route_topk_kernel!,
                    (ids_dev, wts_dev, rl_buf, ne, k, T, c.router_sigmoid, c.expert_weights_scale),
                    T * 256; group = 256, name = "moe topk")
                Mantle.dispatch!(g, moe_flag_inc_kernel!, (abuf.routes,), 1; group = 1, name = "moe route flag")
            end)
            worker = get_cpu_worker!(gm)
            put!(worker.chan, (il, T, T * k, k, ne, seq, abuf))
            H_input = hb
            y_b = batch_ws!(gm, Symbol("moe_yb_$(T)"), Float32, n * T)
            zero_kernel!(dev, 256)(y_b, n * T; ndrange = n * T)
            if has_layer_tensor(w, il, "ffn_up_shexp.weight")
                shy = if T == 1
                    g = gpu_matvec(gm, gm.dense[base * "ffn_gate_shexp.weight"], H_input)
                    u = gpu_matvec(gm, gm.dense[base * "ffn_up_shexp.weight"], H_input)
                    silu_mul_kernel!(dev, 256)(g, u, length(g); ndrange = length(g))
                    gpu_matvec(gm, gm.dense[base * "ffn_down_shexp.weight"], g)
                else
                    g = gpu_matmul_new(gm, gm.dense[base * "ffn_gate_shexp.weight"], H_input, T)
                    u = gpu_matmul_new(gm, gm.dense[base * "ffn_up_shexp.weight"], H_input, T)
                    silu_mul_kernel!(dev, 256)(g, u, length(g); ndrange = length(g))
                    gpu_matmul_new(gm, gm.dense[base * "ffn_down_shexp.weight"], g, T)
                end
                if has_layer_tensor(w, il, "ffn_gate_inp_shexp.weight")
                    gateg = T == 1 ? gpu_matvec(gm, gm.dense[base * "ffn_gate_inp_shexp.weight"], H_input) :
                            gpu_matmul_new(gm, gm.dense[base * "ffn_gate_inp_shexp.weight"], H_input, T)
                    shared_add_kernel!(dev, 256)(y_b, shy, gateg, n, T, true; ndrange = n * T)
                else
                    shared_add_kernel!(dev, 256)(y_b, shy, gm.dummy1, n, T, false; ndrange = n * T)
                end
            end
            cols = tg0.cols; rows_g = tg0.rows
            _ls = gm.expert_layer_slots[il + 1]
            _lbase = isempty(_ls) ? 0 : gm.expert_slot_base[first(_ls)]
            _offu = _lbase + gm.expert_layer_off_up[il + 1]
            _offd = _lbase + gm.expert_layer_off_down[il + 1]
            _lstride = gm.expert_layer_stride[il + 1]
            rt = tg0.ty; rdt = td0.ty
            bt = Symbol(gm.opts.backend)
            tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
            mbg = gpu_bytes_meta(tg0); mbd = gpu_bytes_meta(td0)
            (mbg !== nothing && mbd !== nothing) || return y_b
            beg, bbg, bprg, _ = mbg
            bed, bbd, bprd, _ = mbd
            sbb_g = (256 ÷ beg) * bbg
            sbb_d = (256 ÷ bed) * bbd
            rbg = bprg * bbg
            rbd = bprd * bbd
            qs_h = batch_ws!(gm, Symbol("moe_qs_h_$(T)_$(cols)"), UInt8, T * cols)
            qd_h = batch_ws!(gm, Symbol("moe_qd_h_$(T)_$(cols)"), Float32, T * (cols ÷ 32))
            og = batch_ws!(gm, Symbol("moe_og_$(T)_$(rows_g)"), Float32, T * k * rows_g)
            ou = batch_ws!(gm, Symbol("moe_ou_$(T)_$(rows_g)"), Float32, T * k * rows_g)
            qs_a = batch_ws!(gm, Symbol("moe_qs_a_$(T)_$(rows_g)"), UInt8, T * k * rows_g)
            qd_a = batch_ws!(gm, Symbol("moe_qd_a_$(T)_$(rows_g)"), Float32, T * k * (rows_g ÷ 32))
            yroute = batch_ws!(gm, Symbol("moe_yroute_$(T)"), Float32, T * k * n)
            tot_gu = T * k * rows_g
            tot_d = T * k * n
            nq_act = T * k * (rows_g ÷ 32)
            Base.invokelatest(backend_graph_run!, ops, (gm, :moeB_pipe, il, T, rows_g), g -> begin
                Mantle.dispatch!(g, quant_q8_rows_kernel!,
                    (qs_h, qd_h, H_input, cols, T), cld(T * (cols ÷ 32), 256) * 256;
                    group = 256, name = "moe quant h")
                Mantle.dispatch!(g, moe_res_gateup_kernel!,
                    (og, ou, gm.expert_pool, gm.expert_table_dev, ids_dev, qs_h, qd_h,
                     T * k, k, rows_g, cols, _lstride, _lbase, _offu,
                     rbg, rbg, sbb_g, tg0.scale, il, ne, Val(Int(rt)), Val(bt), tabs...),
                    cld(tot_gu, 8) * 256; group = 256, name = "moe gateup")
                Mantle.dispatch!(g, silu_mul_kernel!, (og, ou, tot_gu), tot_gu; group = 256, name = "moe silu")
                Mantle.dispatch!(g, quant_q8_rows_kernel!, (qs_a, qd_a, og, rows_g, T * k),
                    cld(nq_act, 256) * 256; group = 256, name = "moe quant act")
                Mantle.dispatch!(g, moe_res_down_kernel!,
                    (yroute, gm.expert_pool, gm.expert_table_dev, ids_dev, qs_a, qd_a,
                     T * k, n, rows_g, _lstride, _offd, rbd, sbb_d,
                     td0.scale, il, ne, Val(Int(rdt)), Val(bt), tabs...),
                    cld(tot_d, 8) * 256; group = 256, name = "moe down")
                Mantle.dispatch!(g, moe_res_combine_kernel!, (y_b, yroute, wts_dev, T, k, n),
                    T * n; group = 256, name = "moe combine")
                Mantle.dispatch!(g, moe_wait_done_kernel!, (abuf.routes, abuf.done, 200_000_000), 1;
                    group = 1, name = "moe wait")
                Mantle.dispatch!(g, moe_cpu_add_kernel!, (y_b, abuf.ybuf, n, T), n * T;
                    group = 256, name = "moe cpu add")
            end)
            return y_b
        end
    end
    m = T * k
    abuf = use_graph ? get_moe_async_buf(gm, T, m, n) : nothing
    H_input = nothing
    if use_graph
        hb = batch_ws!(gm, Symbol("moe_h_$(T)"), Float32, n * T)
        rl_buf = batch_ws!(gm, Symbol("moe_rl_$(T)"), Float32, T * ne)
        if abuf !== nothing
            copy_kernel!(dev, 256)(hb, 0, H_b, 0, n * T; ndrange = n * T)
            ids_dev = abuf.ids
            wts_dev = abuf.wts
            Base.invokelatest(backend_graph_run!, ops, (gm, :moeA_async, il, T), g -> begin
                Mantle.dispatch!(g, copy_kernel!, (abuf.hbuf, 0, hb, 0, n * T), n * T; group = 256, name = "moe hcopy")
                Mantle.dispatch!(g, f32_matmul_parallel_kernel!, (rl_buf, router.data, hb, n, ne, T, 0),
                    ne * T * 128; group = 128, name = "moe router")
                Mantle.dispatch!(g, moe_route_topk_kernel!,
                    (ids_dev, wts_dev, rl_buf, ne, k, T, c.router_sigmoid, c.expert_weights_scale),
                    T * 256; group = 256, name = "moe topk")
                Mantle.dispatch!(g, moe_flag_inc_kernel!, (abuf.flag,), 1; group = 1, name = "moe flag")
            end)
        else
            copy_kernel!(dev, 256)(hb, 0, H_b, 0, n * T; ndrange = n * T)
            ids_dev = batch_ws!(gm, Symbol("moe_ids_$(T)"), Int32, m)
            wts_dev = batch_ws!(gm, Symbol("moe_wts_$(T)"), Float32, m)
            Base.invokelatest(backend_graph_run!, ops, (gm, :moeA, il, T), g -> begin
                Mantle.dispatch!(g, f32_matmul_parallel_kernel!, (rl_buf, router.data, hb, n, ne, T, 0),
                    ne * T * 128; group = 128, name = "moe router")
                Mantle.dispatch!(g, moe_route_topk_kernel!,
                    (ids_dev, wts_dev, rl_buf, ne, k, T, c.router_sigmoid, c.expert_weights_scale),
                    T * 256; group = 256, name = "moe topk")
            end)
        end
        rl = rl_buf
        H_input = hb
    else
        rl = T == 1 ? gpu_matvec(gm, router, H_b) : gpu_matmul_new(gm, router, H_b, T)
        ids_dev = batch_ws!(gm, Symbol("moe_ids_$(T)"), Int32, m)
        wts_dev = batch_ws!(gm, Symbol("moe_wts_$(T)"), Float32, m)
        moe_route_topk_kernel!(dev, 256)(ids_dev, wts_dev, rl, ne, k, T,
            c.router_sigmoid, c.expert_weights_scale; ndrange = T * 256)
        H_input = H_b
    end
    _tf1 = _ps ? time_ns() : 0
    if abuf !== nothing
        abuf.seq += 1
        expected = abuf.seq
        fp = abuf.flagp
        while Int(unsafe_load(fp)) < expected
            ccall(:sched_yield, Cint, ())
        end
        ids_h = Vector{Int32}(undef, m)
        wts_h = Vector{Float32}(undef, m)
        GC.@preserve ids_h wts_h begin
            unsafe_copyto!(pointer(ids_h), abuf.idsp, m)
            unsafe_copyto!(pointer(wts_h), abuf.wtsp, m)
        end
    else
        ids_h, wts_h = gpu_to_host_pair(gm, ids_dev, wts_dev, :moe_ids_host, :moe_wts_host)
    end
    _tf2 = _ps ? time_ns() : 0
    table_h = gm.expert_table_host
    hits = 0; misses = 0
    cpu_routes = Tuple{Int,Int,Float32}[]
    tail_rank = gm.opts.tail_skip
    for t in 0:(T - 1)
        top = Int[Int(ids_h[t * k + j + 1]) for j in 0:(k - 1)]
        record_route!(gm, il, top)
        for j in 0:(k - 1)
            idx = t * k + j + 1
            e = Int(ids_h[idx])
            wt = Float32(wts_h[idx])
            slot = (e >= 0 && e < ne) ? Int(table_h[il * ne + e + 1]) : 0
            if slot > 0
                hits += 1
            else
                misses += 1
                if tail_rank > 0 && j >= tail_rank
                    gm.expert_tail_picks += 1
                    gm.expert_tail_dropped += 1
                    continue
                end
                if tail_rank > 0
                    gm.expert_tail_picks += 1
                end
                push!(cpu_routes, (e, t, wt))
            end
        end
    end
    gm.expert_hits += hits
    gm.expert_misses += misses
    _tf3 = _ps ? time_ns() : 0
    h_host = if isempty(cpu_routes)
        nothing
    elseif abuf !== nothing
        hv = Vector{Float32}(undef, n * T)
        GC.@preserve hv unsafe_copyto!(pointer(hv), abuf.hp, n * T)
        hv
    else
        gpu_to_host_pinned(gm, H_input, :moe_h)
    end
    _tf4 = _ps ? time_ns() : 0
    y_b = use_graph ? batch_ws!(gm, Symbol("moe_yb_$(T)"), Float32, n * T) : gpu_f32_zeros(dev, n * T)
    use_graph && zero_kernel!(dev, 256)(y_b, n * T; ndrange = n * T)
    if has_layer_tensor(w, il, "ffn_up_shexp.weight")
        shy = if T == 1
            g = gpu_matvec(gm, gm.dense[base * "ffn_gate_shexp.weight"], H_input)
            u = gpu_matvec(gm, gm.dense[base * "ffn_up_shexp.weight"], H_input)
            silu_mul_kernel!(dev, 256)(g, u, length(g); ndrange = length(g))
            gpu_matvec(gm, gm.dense[base * "ffn_down_shexp.weight"], g)
        else
            g = gpu_matmul_new(gm, gm.dense[base * "ffn_gate_shexp.weight"], H_input, T)
            u = gpu_matmul_new(gm, gm.dense[base * "ffn_up_shexp.weight"], H_input, T)
            silu_mul_kernel!(dev, 256)(g, u, length(g); ndrange = length(g))
            gpu_matmul_new(gm, gm.dense[base * "ffn_down_shexp.weight"], g, T)
        end
        if has_layer_tensor(w, il, "ffn_gate_inp_shexp.weight")
            gateg = T == 1 ? gpu_matvec(gm, gm.dense[base * "ffn_gate_inp_shexp.weight"], H_input) :
                    gpu_matmul_new(gm, gm.dense[base * "ffn_gate_inp_shexp.weight"], H_input, T)
            shared_add_kernel!(dev, 256)(y_b, shy, gateg, n, T, true; ndrange = n * T)
        else
            shared_add_kernel!(dev, 256)(y_b, shy, gm.dummy1, n, T, false; ndrange = n * T)
        end
    end
    if hits > 0 && gm.expert_nslots > 0
        cols = tg0.cols; rows_g = tg0.rows
        _ls = gm.expert_layer_slots[il + 1]
        _lbase = isempty(_ls) ? 0 : gm.expert_slot_base[first(_ls)]
        _offu = _lbase + gm.expert_layer_off_up[il + 1]
        _offd = _lbase + gm.expert_layer_off_down[il + 1]
        _lstride = gm.expert_layer_stride[il + 1]
        rt = tg0.ty; rdt = td0.ty
        bt = Symbol(gm.opts.backend)
        tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
        mbg = gpu_bytes_meta(tg0)
        mbd = gpu_bytes_meta(td0)
        (mbg !== nothing && mbd !== nothing) || return y_b
        beg, bbg, bprg, _ = mbg
        bed, bbd, bprd, _ = mbd
        sbb_g = (256 ÷ beg) * bbg
        sbb_d = (256 ÷ bed) * bbd
        rbg = bprg * bbg
        rbd = bprd * bbd
        qs_h = batch_ws!(gm, Symbol("moe_qs_h_$(T)_$(cols)"), UInt8, T * cols)
        qd_h = batch_ws!(gm, Symbol("moe_qd_h_$(T)_$(cols)"), Float32, T * (cols ÷ 32))
        og = batch_ws!(gm, Symbol("moe_og_$(T)_$(rows_g)"), Float32, m * rows_g)
        ou = batch_ws!(gm, Symbol("moe_ou_$(T)_$(rows_g)"), Float32, m * rows_g)
        qs_a = batch_ws!(gm, Symbol("moe_qs_a_$(T)_$(rows_g)"), UInt8, m * rows_g)
        qd_a = batch_ws!(gm, Symbol("moe_qd_a_$(T)_$(rows_g)"), Float32, m * (rows_g ÷ 32))
        yroute = batch_ws!(gm, Symbol("moe_yroute_$(T)"), Float32, m * n)
        tot_gu = m * rows_g
        tot_d = m * n
        nq_act = m * (rows_g ÷ 32)
        if use_graph
            Base.invokelatest(backend_graph_run!, ops, (gm, :moeB, il, T, rows_g, abuf !== nothing), g -> begin
                Mantle.dispatch!(g, quant_q8_rows_kernel!,
                    (qs_h, qd_h, H_input, cols, T), cld(T * (cols ÷ 32), 256) * 256;
                    group = 256, name = "moe quant h")
                Mantle.dispatch!(g, moe_res_gateup_kernel!,
                    (og, ou, gm.expert_pool, gm.expert_table_dev, ids_dev, qs_h, qd_h,
                     m, k, rows_g, cols, _lstride, _lbase, _offu,
                     rbg, rbg, sbb_g, tg0.scale, il, ne, Val(Int(rt)), Val(bt), tabs...),
                    cld(tot_gu, 8) * 256; group = 256, name = "moe gateup")
                Mantle.dispatch!(g, silu_mul_kernel!, (og, ou, tot_gu), tot_gu;
                    group = 256, name = "moe silu")
                Mantle.dispatch!(g, quant_q8_rows_kernel!,
                    (qs_a, qd_a, og, rows_g, m), cld(nq_act, 256) * 256;
                    group = 256, name = "moe quant act")
                Mantle.dispatch!(g, moe_res_down_kernel!,
                    (yroute, gm.expert_pool, gm.expert_table_dev, ids_dev, qs_a, qd_a,
                     m, n, rows_g, _lstride, _offd, rbd, sbb_d,
                     td0.scale, il, ne, Val(Int(rdt)), Val(bt), tabs...),
                    cld(tot_d, 8) * 256; group = 256, name = "moe down")
                Mantle.dispatch!(g, moe_res_combine_kernel!, (y_b, yroute, wts_dev, T, k, n),
                    T * n; group = 256, name = "moe combine")
            end)
        else
            quant_q8_rows_kernel!(dev, 256)(qs_h, qd_h, H_input, cols, T;
                ndrange = cld(T * (cols ÷ 32), 256) * 256)
            moe_res_gateup_kernel!(dev, 256)(og, ou, gm.expert_pool, gm.expert_table_dev,
                ids_dev, qs_h, qd_h, m, k, rows_g, cols, _lstride,
                _lbase, _offu, rbg, rbg, sbb_g, tg0.scale,
                il, ne, Val(Int(rt)), Val(bt), tabs...; ndrange = cld(tot_gu, 8) * 256)
            silu_mul_kernel!(dev, 256)(og, ou, tot_gu; ndrange = tot_gu)
            quant_q8_rows_kernel!(dev, 256)(qs_a, qd_a, og, rows_g, m;
                ndrange = cld(nq_act, 256) * 256)
            moe_res_down_kernel!(dev, 256)(yroute, gm.expert_pool, gm.expert_table_dev,
                ids_dev, qs_a, qd_a, m, n, rows_g, _lstride,
                _offd, rbd, sbb_d, td0.scale, il, ne,
                Val(Int(rdt)), Val(bt), tabs...; ndrange = cld(tot_d, 8) * 256)
            moe_res_combine_kernel!(dev, 256)(y_b, yroute, wts_dev, T, k, n;
                ndrange = T * n)
        end
    end
    _tf5 = _ps ? time_ns() : 0
    _tcpu = 0
    if !isempty(cpu_routes) && get(ENV, "STRATA_SKIP_CPU", "0") != "1"
        acc = cpu_moe_forward!(gm, il, h_host, cpu_routes, T)
        _tcpu = _ps ? time_ns() - _tf5 : 0
        addg = gpu_upload_async!(gm, :moe_cpu_host, :moe_cpu_dev, acc)
        add_inplace_kernel!(dev, 256)(y_b, addg, n * T; ndrange = n * T)
    end
    if _ps
        _tf6 = time_ns()
        println(stderr, "  fastmo il=$il T=$T hits=$hits miss=$misses cpurn=", length(cpu_routes),
            " launch=", round((_tf1-_tf0)/1e6,digits=2),
            " pair=", round((_tf2-_tf1)/1e6,digits=2),
            " clsfy=", round((_tf3-_tf2)/1e6,digits=2),
            " hhost=", round((_tf4-_tf3)/1e6,digits=2),
            " gpuq=", round((_tf5-_tf4)/1e6,digits=2),
            " cpu=", round(_tcpu/1e6,digits=2),
            " add=", round((_tf6-_tf5-_tcpu)/1e6,digits=2),
            " tot=", round((_tf6-_tf0)/1e6,digits=2)); flush(stderr)
    end
    return y_b
end

function batch_moe!(gm::GPUModel, il::Int, H_b, T::Int)
    if !gm.in_prefill && T <= 4
        r = gpu_moe_fast_decode!(gm, il, H_b, T)
        r === nothing || return r
    end
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    base = "blk.$il."
    n = c.n_embd
    _bm = _bp_on()
    _ps2 = get(ENV, "STRATA_PROF_STEP", "0") == "1"
    _tm0 = _bm ? time_ns() : 0
    _q0 = _ps2 ? time_ns() : 0
    router_g = gm.dense[base * "ffn_gate_inp.weight"]
    rl = gpu_matmul_new(gm, router_g, H_b, T)
    _q1 = _ps2 ? time_ns() : 0
    rl_host = gpu_to_host_pinned(gm, rl, :batch_router)
    _q2 = _ps2 ? time_ns() : 0
    n_exp = c.n_expert
    k = c.n_expert_used
    res_map = Dict{Int,Tuple{Vector{Int32},Vector{Float32}}}()
    miss_map = Dict{Int,Tuple{Vector{Int32},Vector{Float32}}}()
    route_ids = Vector{Vector{Int}}(undef, T)
    for t in 0:(T - 1)
        p = rl_host[(t * n_exp + 1):((t + 1) * n_exp)]
        c.router_sigmoid ? (p .= sigmoid.(p)) : softmax!(p)
        top = InferStrata.top_k(p, k)
        sump = max(sum((p[e + 1] for e in top); init = 0.0f0), 6.103515625f-5)
        scale = 1.0f0 / sump * (c.expert_weights_scale == 0 ? 1.0f0 : c.expert_weights_scale)
        route_ids[t + 1] = top
        record_route!(gm, il, top)
        for e in top
            wt = Float32(p[e + 1] * scale)
            m = haskey(gm.expert_owner_slot, (il, e)) ? res_map : miss_map
            if haskey(m, e)
                push!(m[e][1], Int32(t)); push!(m[e][2], wt)
            else
                m[e] = (Int32[t], Float32[wt])
            end
        end
    end
    _q3 = _ps2 ? time_ns() : 0
    y_b = gpu_f32_zeros(dev, n * T)
    # Shared expert (single batch GEMMs)
    if has_layer_tensor(gm.m.w, il, "ffn_up_shexp.weight")
        shg = gpu_matmul_new(gm, gm.dense[base * "ffn_gate_shexp.weight"], H_b, T)
        shu = gpu_matmul_new(gm, gm.dense[base * "ffn_up_shexp.weight"], H_b, T)
        silu_mul_kernel!(dev, 256)(shg, shu, length(shg); ndrange = length(shg))
        shy = gpu_matmul_new(gm, gm.dense[base * "ffn_down_shexp.weight"], shg, T)
        if has_layer_tensor(gm.m.w, il, "ffn_gate_inp_shexp.weight")
            gateg = gpu_matmul_new(gm, gm.dense[base * "ffn_gate_inp_shexp.weight"], H_b, T)
            shared_add_kernel!(dev, 256)(y_b, shy, gateg, n, T, true; ndrange = n * T)
        else
            shared_add_kernel!(dev, 256)(y_b, shy, gm.dummy1, n, T, false; ndrange = n * T)
        end
    end
    # Split missing experts between GPU staging and CPU when --prefill-cpu requests it.
    # Pick fewest-routed-row experts first (mirrors RustingStrata split_cpu_experts).
    miss_keys = sort!(collect(keys(miss_map)))
    decode_batch = !gm.in_prefill
    stage_decode = decode_batch && (get(ENV, "STRATA_STAGE_DECODE", "0") == "1" || gm.opts.host_share > 0) && gm.expert_stage_n > 0
    use_cpu = (decode_batch && !stage_decode) || (gm.in_prefill && gm.opts.prefill_cpu && gm.opts.cpu_frac != 0.0)
    frac = gm.opts.cpu_frac >= 0 ? gm.opts.cpu_frac : gm.expert_cpu_frac
    cpu_miss_keys = Int[]
    gpu_miss_keys = Int[]
    # A missing expert cannot be staged without a device slot. In that case
    # every miss belongs to the CPU, regardless of the requested CPU share.
    # Otherwise stage_expert_tensors! returns nothing and loses the contribution.
    if gm.expert_stage_n == 0 || (decode_batch && !stage_decode)
        cpu_miss_keys = miss_keys
    elseif decode_batch && stage_decode
        gpu_miss_keys = miss_keys
    elseif use_cpu && !isempty(miss_keys)
        count_m = length(miss_keys)
        rows(e) = length(miss_map[e][1])
        row_total = sum(rows(e) for e in miss_keys)
        target = 2.0 * count_m * row_total * frac
        sort!(miss_keys; by = e -> (rows(e), e))
        cpu_cost = 0
        take = 0
        for e in miss_keys
            cost_e = row_total + count_m * rows(e)
            if cpu_cost + cost_e * 0.5 > target
                break
            end
            cpu_cost += cost_e
            take += 1
        end
        take = max(take, 1)
        cpu_miss_keys = sort!(miss_keys[1:take])
        gpu_miss_keys = sort!(miss_keys[(take + 1):end])
    else
        gpu_miss_keys = miss_keys
    end
    _q4 = _ps2 ? time_ns() : 0
    # Kick off file-system readahead for all missing experts now, before the
    # shared and resident-expert GPU work, so disk I/O overlaps that work.
    if !isempty(gpu_miss_keys)
        for e in gpu_miss_keys
            for name in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
                has_layer_tensor(gm.m.w, il, name) || continue
                t = tensor_expert(layer_tensor(gm.m.w, il, name), e, max(c.n_expert, 1))
                madvise_tensor!(t; advice=3)
            end
        end
    end
    _tm1 = _bm ? time_ns() : 0
    # Build index/weight arrays for GPU routed experts (resident + staged misses).
    idxs_v = Int32[]; wts_v = Float32[]
    res_slices = Tuple{Int,Int,Int}[]
    for e in sort!(collect(keys(res_map)))
        toks, wts = res_map[e]
        off = length(idxs_v)
        append!(idxs_v, toks); append!(wts_v, wts)
        push!(res_slices, (e, off, length(toks)))
    end
    gpu_miss_slices = Tuple{Int,Int,Int}[]
    for e in gpu_miss_keys
        toks, wts = miss_map[e]
        off = length(idxs_v)
        append!(idxs_v, toks); append!(wts_v, wts)
        push!(gpu_miss_slices, (e, off, length(toks)))
    end
    idxs_gpu = isempty(idxs_v) ? nothing : Mantle.devicearray(dev, idxs_v)
    wts_gpu = isempty(wts_v) ? nothing : Mantle.devicearray(dev, wts_v)
    # Copy selected token activations to host before launching GPU experts so CPU share overlaps GPU work.
    _q5 = _ps2 ? time_ns() : 0
    h_host = isempty(cpu_miss_keys) ? nothing : gpu_to_host_pinned(gm, H_b, :batch_h)
    cpu_routes_prefill = Tuple{Int,Int,Float32}[]
    _cpu_task = nothing
    _cpu_start_t = time()
    if !isempty(cpu_miss_keys)
        for e in cpu_miss_keys
            toks, wts = miss_map[e]
            for i in eachindex(toks)
                push!(cpu_routes_prefill, (e, Int(toks[i]), Float32(wts[i])))
            end
        end
        _cpu_task = Threads.@spawn cpu_moe_forward!(gm, il, h_host, cpu_routes_prefill, T)
    end
    _q6 = _ps2 ? time_ns() : 0
    # Expert work buffers reused across all experts of the layer.
    if !isempty(res_slices) || !isempty(gpu_miss_slices)
        first_e = !isempty(res_slices) ? res_slices[1][1] : gpu_miss_slices[1][1]
        tup0 = isempty(res_slices) ? nothing : resident_expert_tensors(gm, il, first_e)
        if tup0 === nothing
            ne = max(c.n_expert, 1); w = gm.m.w
            function gmeta(name)
                t = tensor_expert(layer_tensor(w, il, name), 0, ne)
                mb = gpu_bytes_meta(t)
                be, bb, bpr = mb === nothing ? (32, 0, 0) : (mb[1], mb[2], mb[3])
                return GpuTensor(t.ty, t.cols, t.rows, t.scale, nothing, false, be, bb, bpr, 0, 0)
            end
            gt0 = gmeta("ffn_gate_exps.weight")
            ut0 = gmeta("ffn_up_exps.weight")
            dt0 = gmeta("ffn_down_exps.weight")
            rows_g = gt0.rows; rows_u = ut0.rows
        else
            rows_g = tup0[1].rows; rows_u = tup0[2].rows
            gt0 = tup0[1]; ut0 = tup0[2]; dt0 = tup0[3]
        end
        rows_g == rows_u || error("expert gate/up rows differ")
        bg = gpu_f32_zeros(dev, rows_g * T)
        bu = gpu_f32_zeros(dev, rows_u * T)
        bd = gpu_f32_zeros(dev, n * T)
        tabs = gpu_tables_args(dev, gm.ctxgpu.tables)
        bt = Symbol(gm.opts.backend)
        use_q8 = q8_gemv_supported(gt0.ty) && q8_gemv_supported(ut0.ty) && q8_gemv_supported(dt0.ty) &&
                 gt0.cols % 256 == 0 && rows_g % 256 == 0 && rows_g <= max(rows_g, n)
        # Quantize all token activations once for the gate/up dp4a path.
        qs_h = nothing; qd_h = nothing; qs_a = nothing; qd_a = nothing
        if use_q8
            maxc = max(gt0.cols, rows_g)
            qs_h = batch_ws!(gm, :pref_qs, UInt8, T * gt0.cols)
            qd_h = batch_ws!(gm, :pref_qd, Float32, T * (gt0.cols ÷ 32))
            qs_a = batch_ws!(gm, :pref_qsa, UInt8, T * rows_g)
            qd_a = batch_ws!(gm, :pref_qda, Float32, T * (rows_g ÷ 32))
            quant_q8_rows_kernel!(dev, 256)(qs_h, qd_h, H_b, gt0.cols, T;
                ndrange = cld(T * (gt0.cols ÷ 32), 256) * 256)
        end
        sbb_g = (256 ÷ gt0.be) * gt0.bb
        sbb_u = (256 ÷ ut0.be) * ut0.bb
        sbb_d = (256 ÷ dt0.be) * dt0.bb
        q8_limit = 64
        function run_expert_q8!(tup, off, m)
            gt, ut, dt_ = tup
            nw_g = cld(rows_g * cld(m, 8), 8) * 256
            q8_matmul_grouped_kernel!(dev, 256)(bg, gt.data, gt.byteoff, qs_h, qd_h, idxs_gpu, off,
                rows_g, gt.cols, m, rows_g, 0, true, gt.bpr * gt.bb, sbb_g, gt.scale,
                Val(Int(gt.ty)), Val(bt), tabs...; ndrange = nw_g)
            q8_matmul_grouped_kernel!(dev, 256)(bu, ut.data, ut.byteoff, qs_h, qd_h, idxs_gpu, off,
                rows_u, ut.cols, m, rows_g, 0, true, ut.bpr * ut.bb, sbb_u, ut.scale,
                Val(Int(ut.ty)), Val(bt), tabs...; ndrange = nw_g)
            silu_mul_kernel!(dev, 256)(bg, bu, rows_g * m; ndrange = rows_g * m)
            quant_q8_rows_kernel!(dev, 256)(qs_a, qd_a, bg, rows_g, m;
                ndrange = cld(m * (rows_g ÷ 32), 256) * 256)
            nw_d = cld(dt_.rows * cld(m, 8), 8) * 256
            q8_matmul_grouped_kernel!(dev, 256)(bd, dt_.data, dt_.byteoff, qs_a, qd_a, idxs_gpu, off,
                dt_.rows, dt_.cols, m, n, 0, false, dt_.bpr * dt_.bb, sbb_d, dt_.scale,
                Val(Int(dt_.ty)), Val(bt), tabs...; ndrange = nw_d)
            scatter_add_cols_kernel!(dev, 256)(y_b, bd, idxs_gpu, wts_gpu, off, n, m;
                ndrange = (n, m))
        end
        function run_expert_gpu!(tup, off, m)
            if use_q8 && m <= q8_limit
                return run_expert_q8!(tup, off, m)
            end
            gt, ut, dt_ = tup
            if m <= 8
                fused_quant_matmul_kernel!(dev, 32)(bg, gt.data, gt.byteoff, H_b, idxs_gpu, off,
                    gt.cols, gt.rows, m, rows_g, true, gt.bpr, gt.bb, gt.be, gt.scale,
                    Val(Int(gt.ty)), tabs...; ndrange = rows_g * m * 32)
                fused_quant_matmul_kernel!(dev, 32)(bu, ut.data, ut.byteoff, H_b, idxs_gpu, off,
                    ut.cols, ut.rows, m, rows_g, true, ut.bpr, ut.bb, ut.be, ut.scale,
                    Val(Int(ut.ty)), tabs...; ndrange = rows_g * m * 32)
                silu_mul_kernel!(dev, 256)(bg, bu, rows_g * m; ndrange = rows_g * m)
                fused_quant_matmul_kernel!(dev, 32)(bd, dt_.data, dt_.byteoff, bg, idxs_gpu, 0,
                    dt_.cols, dt_.rows, m, n, false, dt_.bpr, dt_.bb, dt_.be, dt_.scale,
                    Val(Int(dt_.ty)), tabs...; ndrange = n * m * 32)
            else
                gpu_matmul_into!(bg, gm, gt, H_b, m; idxs = idxs_gpu, idx_off = off, out_nt = T)
                gpu_matmul_into!(bu, gm, ut, H_b, m; idxs = idxs_gpu, idx_off = off, out_nt = T)
                silu_mul_kernel!(dev, 256)(bg, bu, rows_g * m; ndrange = rows_g * m)
                gpu_matmul_into!(bd, gm, dt_, bg, m; out_nt = T)
            end
            scatter_add_cols_kernel!(dev, 256)(y_b, bd, idxs_gpu, wts_gpu, off, n, m;
                ndrange = (n, m))
        end
        for (e, off, m) in res_slices
            tup = resident_expert_tensors(gm, il, e)
            tup === nothing && continue
            run_expert_gpu!(tup, off, m)
        end
        if !isempty(gpu_miss_slices) && gm.expert_stage_n > 0
            gs = min(gm.expert_stage_n, 16)
            i = 1
            while i <= length(gpu_miss_slices)
                grp = gpu_miss_slices[i:min(i + gs - 1, length(gpu_miss_slices))]
                eks = Int[g[1] for g in grp]
                tups = stage_expert_group!(gm, il, eks)
                if tups !== nothing
                    for (j, (e, off, m)) in enumerate(grp)
                        tup = tups[j]
                        tup === nothing && continue
                        run_expert_gpu!(tup, off, m)
                    end
                else
                    for (e, off, m) in grp
                        tup = stage_expert_tensors!(gm, il, e)
                        tup === nothing && continue
                        run_expert_gpu!(tup, off, m)
                    end
                end
                i += length(grp)
            end
        else
            for (e, off, m) in gpu_miss_slices
                tup = stage_expert_tensors!(gm, il, e)
                tup === nothing && continue
                run_expert_gpu!(tup, off, m)
            end
        end
    end
    _q7 = _ps2 ? time_ns() : 0
    _bp_sync(gm)
    _tm2 = _bm ? time_ns() : 0
    # CPU share for prefill: overlapped with GPU staging and expert kernels.
    if !isempty(cpu_miss_keys)
        cpu_y = fetch(_cpu_task)
        cpudt = time() - _cpu_start_t
        t1 = time()
        cy_gpu = gpu_upload_async!(gm, :batch_cpu_host, :batch_cpu_dev, cpu_y)
        add_inplace_kernel!(dev, 256)(y_b, cy_gpu, n * T; ndrange = n * T)
        _dbf = get(ENV, "STRATA_PROF_CPU", "") == "1"
        _dbf && println(stderr, "    cpu_moe il=$il routes=", length(cpu_routes_prefill), " cpu=", round(cpudt*1e3,digits=2), " upload=", round((time()-t1)*1e3,digits=2))
    end
    _bp_sync(gm)
    if _ps2
        _q8 = time_ns()
        println(stderr, "  bmo il=$il T=$T res=", length(res_slices), " gmiss=", length(gpu_miss_slices),
            " cmiss=", length(cpu_miss_keys),
            " route=", round((_q1-_q0)/1e6,digits=2),
            " rlh=", round((_q2-_q1)/1e6,digits=2),
            " map=", round((_q3-_q2)/1e6,digits=2),
            " shared=", round((_q4-_q3)/1e6,digits=2),
            " split=", round((_q5-_q4)/1e6,digits=2),
            " hhost=", round((_q6-_q5)/1e6,digits=2),
            " experts=", round((_q7-_q6)/1e6,digits=2),
            " sync=", round((_tm2-_q7)/1e6,digits=2),
            " cpu=", round((_q8-_tm2)/1e6,digits=2),
            " tot=", round((_q8-_q0)/1e6,digits=2)); flush(stderr)
    end
    if _bm
        _tm3 = time_ns()
        println(stderr, "  moe il=$il T=$T res=", length(res_slices), " gmiss=", length(gpu_miss_slices),
            " cmiss=", length(cpu_miss_keys), " route=", round((_tm1-_tm0)/1e6,digits=1),
            " gpu=", round((_tm2-_tm1)/1e6,digits=1), " cpu=", round((_tm3-_tm2)/1e6,digits=1),
            " tot=", round((_tm3-_tm0)/1e6,digits=1)); flush(stderr)
    end
    return y_b
end

function batch_mtp_fill!(gm::GPUModel, ms::GPUMtp, tokens::Vector{Int}, R_b, T::Int)
    T < 2 && return
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    il = c.n_layer
    n = c.n_embd; hc = c.hc_n; d = hc * n
    Tp = T - 1
    # Embeddings of tokens[2..T]
    eh = Vector{Float32}(undef, Tp * n)
    for t in 0:(Tp - 1)
        x = embed(gm.m, tokens[t + 2])
        copyto!(eh, t * n + 1, x, 1, n)
    end
    E_gpu = Mantle.devicearray(dev, eh)
    enorm = gpu_vec_layer(gm, il, "nextn.enorm.weight")
    en_norm = gpu_f32_zeros(dev, Tp * n)
    rms_norm_rows_parallel_kernel!(dev, 128)(en_norm, E_gpu, enorm, Tp, n, c.eps, 1; ndrange = (Tp) * 128)
    # Hidden stacks of tokens[1..T-1]
    Hid = Mantle.devicearray(dev, Float32, (Tp * d,))
    copy_slice_kernel!(dev, 256)(Hid, 0, R_b, 0, Tp * d; ndrange = Tp * d)
    hnorm = gpu_vec_layer(gm, il, "nextn.hnorm.weight")
    hn_norm = gpu_f32_zeros(dev, Tp * d)
    rms_norm_rows_parallel_kernel!(dev, 128)(hn_norm, Hid, hnorm, Tp * hc, n, c.eps, hc;
                                    ndrange = Tp * hc * 128)
    X_b = gpu_f32_zeros(dev, Tp * hc * 2 * n)
    mtp_pack_eh_kernel!(dev, 256)(X_b, en_norm, hn_norm, n, hc, Tp;
        ndrange = cld(Tp * hc * 2 * n, 256) * 256)
    proj = gm.dense["blk.$il.nextn.eh_proj.weight"]
    R_mtp = gpu_matmul_new(gm, proj, X_b, Tp * hc)
    H_b, inj_b = batch_hc_read!(gm, R_mtp, "blk.$il.hc_attn_", Tp)
    mix_b = batch_attention!(gm, il, ms.kv, H_b, ms.pos, Tp; snapshots=nothing)
    batch_hc_write!(gm, R_mtp, mix_b, inj_b, Tp)
    H_b, inj_b = batch_hc_read!(gm, R_mtp, "blk.$il.hc_ffn_", Tp)
    ffn_b = is_moe_layer(c, il) ? batch_moe!(gm, il, H_b, Tp) : batch_dense_ffn!(gm, il, H_b, Tp)
    batch_hc_write!(gm, R_mtp, ffn_b, inj_b, Tp)
    ms.pos += Tp
    return
end

function gpu_prefill_batch_chunk!(gm::GPUModel, st::GPUState, tokens::Vector{Int};
                                  snapshots=nothing, is_prefill::Bool=true,
                                  fill_mtp::Bool=true, all_logits::Bool=false,
                                  hids_out=nothing, shortlist::Bool=false)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    T = length(tokens)
    T > 0 || return Float32[]
    pos0 = st.pos
    hc = c.hc_n
    n = c.n_embd
    d = hc * n
    if st.mtp !== nothing && gm.opts.mtp <= 0
        st.mtp = nothing
    end
    if snapshots !== nothing
        for k in 1:(T - 1)
            snapshots[k] = GPUSnapshot(Vector{Any}(undef, c.n_layer), pos0 + k,
                            [pos0 + k, pos0 + k, pos0 + k, pos0 + k],
                            nothing, copy(st.ple_prev), st.ctx)
        end
    end
    # Read PLE n-gram rows and build base residual stack + PLE input matrix on host.
    base_host = Vector{Float32}(undef, d * T)
    emb_b = nothing
    if c.n_embd_ple > 0
        emb_host = Vector{Float32}(undef, n * T)
        for (ti, tok) in enumerate(tokens)
            x = embed(gm.m, tok)
            for s in 0:(hc - 1)
                copyto!(base_host, (ti - 1) * d + s * n + 1, x, 1, n)
            end
            e = ple_embed(gm.m, st.ple_prev, tok)
            copyto!(emb_host, (ti - 1) * n + 1, e, 1, n)
            if snapshots !== nothing && ti <= T - 1
                snapshots[ti].ple_prev = copy(st.ple_prev)
            end
        end
        emb_b = Mantle.devicearray(dev, emb_host)
    else
        for (ti, tok) in enumerate(tokens)
            x = embed(gm.m, tok)
            for s in 0:(hc - 1)
                copyto!(base_host, (ti - 1) * d + s * n + 1, x, 1, n)
            end
        end
    end
    ops = gm.ctxgpu.ops
    dense_graph = snapshots !== nothing && T <= 4 && !is_prefill &&
                  Base.invokelatest(backend_graph_available, ops)
    verify_pos_b = nothing
    if dense_graph
        R_b = gpu_upload_async!(gm, Symbol("verify_R_host_$(T)"), Symbol("verify_R_$(T)"), base_host)
        verify_pos_b = gpu_upload_async!(gm, Symbol("verify_pos_host_$(T)"), Symbol("verify_pos_$(T)"), Int32[pos0])
        Base.invokelatest(backend_synchronize, ops)
    else
        R_b = Mantle.devicearray(dev, base_host)
    end
    gm.in_prefill = is_prefill
    mtp_on = fill_mtp && gm.has_mtp && gm.opts.mtp > 0 && st.mtp !== nothing
    if mtp_on && pos0 > 0 && st.mtp.pos + 1 == pos0 && length(st.last_hid) == d
        gpu_mtp_step!(gm, st.mtp, st.last_hid, tokens[1]; head=false)
    end
    _bp = _bp_on()
    _tchunk = time_ns()
    _pl = get(ENV, "STRATA_PROF_LAYER", "0") == "1"
    for il in 0:(c.n_layer - 1)
        _lstart = _pl ? time_ns() : 0
        _tl = _bp ? time_ns() : 0
        if has_layer_tensor(gm.m.w, il, "ple_key.weight")
            batch_ple_layer!(gm, il, R_b, emb_b, st, T; snapshots=snapshots)
        end
        _t1 = _bp ? time_ns() : 0
        ls = st.layers[il + 1]
        if dense_graph && ls isa GpuRecurrentState
            _bp_sync(gm); _t2 = _bp ? time_ns() : 0
            state = Base.invokelatest(backend_graph_run!, ops, (gm, :delta_dense, il, T, st), g -> begin
                Hs, inj = batch_hc_read!(gm, R_b, "blk.$il.hc_attn_", T)
                local tmp_snaps = nothing
                if snapshots !== nothing
                    tmp_snaps = Any[GPUSnapshot(Vector{Any}(undef, c.n_layer), 0,
                        [0, 0, 0, 0], nothing, Int[], gm.ctx) for _ in 1:(T - 1)]
                end
                mix = batch_deltanet!(gm, il, ls, Hs, T; snapshots=tmp_snaps)
                batch_hc_write!(gm, R_b, mix, inj, T)
                H2, inj2 = batch_hc_read!(gm, R_b, "blk.$il.hc_ffn_", T)
                return (H = H2, inj = inj2, snaps = tmp_snaps)
            end)
            H_b = state.H; inj_b = state.inj
            if snapshots !== nothing
                for k in 1:(T - 1)
                    snapshots[k].layers[il + 1] = state.snaps[k].layers[il + 1]
                end
            end
            _bp_sync(gm); _t3 = _bp ? time_ns() : 0
            _t4 = _t3
        elseif dense_graph && ls isa GpuAttnState && ls.window == 0 &&
               (ls.k_mode == 0 || ls.k_mode == 1 || ls.k_mode == 2 || ls.k_mode == 3) &&
               (ls.v_mode == 0 || ls.v_mode == 1 || ls.v_mode == 2 || ls.v_mode == 3) &&
               (pos0 + T) ÷ QSA_POOL <= c.idx_top_k ÷ QSA_POOL
            _bp_sync(gm); _t2 = _bp ? time_ns() : 0
            qsa_a = c.idx_top_k > 0 && il < c.n_layer && has_layer_tensor(gm.m.w, il, "indexer.k_proj.weight")
            state = Base.invokelatest(backend_graph_run!, ops,
                (gm, :attn_dense, il, T, st, mod(pos0, 4), qsa_a), g -> begin
                Hs, inj = batch_hc_read!(gm, R_b, "blk.$il.hc_attn_", T)
                local tmp_snaps = nothing
                if snapshots !== nothing
                    tmp_snaps = Any[GPUSnapshot(Vector{Any}(undef, c.n_layer), 0,
                        [0, 0, 0, 0], nothing, Int[], gm.ctx) for _ in 1:(T - 1)]
                end
                mix = batch_attention_graph!(gm, il, ls, Hs, pos0, T, verify_pos_b; snapshots=tmp_snaps)
                batch_hc_write!(gm, R_b, mix, inj, T)
                H2, inj2 = batch_hc_read!(gm, R_b, "blk.$il.hc_ffn_", T)
                return (H = H2, inj = inj2, snaps = tmp_snaps)
            end)
            H_b = state.H; inj_b = state.inj
            if snapshots !== nothing
                for k in 1:(T - 1)
                    snapshots[k].layers[il + 1] = state.snaps[k].layers[il + 1]
                end
            end
            _bp_sync(gm); _t3 = _bp ? time_ns() : 0
            _t4 = _t3
        else
            H_b, inj_b = batch_hc_read!(gm, R_b, "blk.$il.hc_attn_", T)
            _bp_sync(gm); _t2 = _bp ? time_ns() : 0
            mix_b = if ls isa GpuRecurrentState
                batch_deltanet!(gm, il, ls, H_b, T; snapshots=snapshots)
            else
                batch_attention!(gm, il, ls, H_b, pos0, T; snapshots=snapshots)
            end
            _bp_sync(gm); _t3 = _bp ? time_ns() : 0
            batch_hc_write!(gm, R_b, mix_b, inj_b, T)
            H_b, inj_b = batch_hc_read!(gm, R_b, "blk.$il.hc_ffn_", T)
            _bp_sync(gm); _t4 = _bp ? time_ns() : 0
        end
        ffn_b = is_moe_layer(c, il) ? batch_moe!(gm, il, H_b, T) : batch_dense_ffn!(gm, il, H_b, T)
        _bp_sync(gm); _t5 = _bp ? time_ns() : 0
        batch_hc_write!(gm, R_b, ffn_b, inj_b, T)
        _bp_sync(gm); _t6 = _bp ? time_ns() : 0
        if _pl
            println(stderr, "L$il ", round((time_ns()-_lstart)/1e6,digits=1), "ms"); flush(stderr)
        end
        if _bp
            println(stderr, "layer $il: ple=", round((_t1-_tl)/1e6,digits=1),
                " hcra=", round((_t2-_t1)/1e6,digits=1),
                " mix=", round((_t3-_t2)/1e6,digits=1),
                " hw=", round((_t4-_t3)/1e6,digits=1),
                " ffn=", round((_t5-_t4)/1e6,digits=1),
                " hcw=", round((_t6-_t5)/1e6,digits=1),
                " tot=", round((_t6-_tl)/1e6,digits=1)); flush(stderr)
        end
    end
    _bp && (println(stderr, "chunk T=$T total=", round((time_ns()-_tchunk)/1e6,digits=1)); flush(stderr))
    # Hidden stack per token (for MTP pending and verification).
    if hids_out !== nothing
        for i in 0:(T - 1)
            a = Mantle.devicearray(dev, Float32, (d,))
            copy_slice_kernel!(dev, 256)(a, 0, R_b, i * d, d; ndrange = d)
            hids_out[i + 1] = a
        end
    end
    last_stack = Mantle.devicearray(dev, Float32, (d,))
    copy_slice_kernel!(dev, 256)(last_stack, 0, R_b, (T - 1) * d, d; ndrange = d)
    if mtp_on && T > 1
        batch_mtp_fill!(gm, st.mtp, tokens, R_b, T)
    end
    st.last_hid = last_stack
    st.pos += T
    st.rope_pos = [pos0 + T, pos0 + T, pos0 + T, pos0 + T]
    headname = has_tensor(gm.m.w, "output.weight") ? "output.weight" : "token_embd.weight"
    if all_logits
        h, _ = batch_hc_read!(gm, R_b, "output_hc_", T; with_inject=false)
        return gpu_head_logits_batch!(gm, gm.dense[headname], h, T; shortlist=shortlist)
    end
    h, _ = gpu_hc_read!(gm, last_stack, "output_hc_"; with_inject=false)
    logits = gpu_head_logits(gm, gm.dense[headname], h; shortlist=shortlist)
    return logits
end

"""Batched verification forward for speculative decode. Returns per-token
logits, per-token hidden stacks, and rollback snapshots for prefixes 1..nt-1."""
function gpu_verify_batch!(gm::GPUModel, st::GPUState, toks::Vector{Int}; shortlist::Bool=false)
    nt = length(toks)
    hids = Vector{Any}(undef, nt)
    snaps = Vector{Any}(undef, nt - 1)
    logits = gpu_prefill_batch_chunk!(gm, st, toks; snapshots=snaps, is_prefill=false,
                                      fill_mtp=false, all_logits=true, hids_out=hids, shortlist=shortlist)
    return logits, hids, snaps
end

const _WARMED_GPU = Ref(false)

function warm_gpu_kernels!(gm::GPUModel)
    get(ENV, "STRATA_NO_WARM", "0") == "1" && return
    _WARMED_GPU[] && return
    c = gm.m.cfg
    (c.n_vocab > 65536 && c.n_layer >= 16) || return
    _WARMED_GPU[] = true
    dev = gm.ctxgpu.dev
    old_counts = copy(gm.expert_counts)
    old_long = copy(gm.expert_long)
    old_prompt = copy(gm.expert_prompt)
    old_recorded = gm.expert_recorded
    old_tokens = gm.expert_tokens
    old_hits = gm.expert_hits
    old_misses = gm.expert_misses
    old_cpu = gm.expert_cpu_frac
    old_prefill = gm.in_prefill
    try
        nw = min(12, max(2, c.n_vocab - 1))
        toks = Int[10 + i for i in 0:(nw - 1)]
        # Warm the batched prefill path (T >= 8 triggers cuBLAS/dequant kernels).
        stp = gpu_state_new(gm; ctx=16)
        stp.mtp === nothing || (stp.mtp.pos = 0)
        gm.in_prefill = true
        gpu_prefill_batch_chunk!(gm, stp, toks; snapshots=nothing, is_prefill=true,
            fill_mtp=(gm.has_mtp && gm.opts.mtp > 0), all_logits=false, hids_out=nothing)
        # Warm verification + shortlist head kernels.
        stv = gpu_state_new(gm; ctx=16)
        stv.mtp = nothing
        snaps = Vector{Any}(undef, 1)
        hids = Vector{Any}(undef, 2)
        gpu_prefill_batch_chunk!(gm, stv, Int[toks[1], toks[2]]; snapshots=snaps,
            is_prefill=false, fill_mtp=false, all_logits=true, hids_out=hids, shortlist=true)
        # Warm plain decode step and MTP draft head kernels.
        gpu_step_h!(gm, stv, toks[3]; prefill=false, shortlist=true)
        if gm.has_mtp
            ms = gpu_mtp_new(gm; ctx=16)
            hz = gpu_f32_zeros(dev, c.hc_n * c.n_embd)
            gpu_mtp_step!(gm, ms, hz, toks[2]; head=true, shortlist=true)
            stv.mtp = ms
        end
        if gm.opts.mtp > 0 && stv.mtp !== nothing
            smp = Sampler(temp=0.0f0)
            gpu_spec_step!(gm, stv, smp, toks[4], stv.last_hid, 2)
        end
        Base.invokelatest(backend_synchronize, gm.ctxgpu.ops)
    catch e
        gm.opts.verbose && println(stderr, "warmup skipped: ", sprint(showerror, e))
    finally
        gm.expert_counts .= old_counts
        gm.expert_long .= old_long
        gm.expert_prompt .= old_prompt
        gm.expert_recorded = old_recorded
        gm.expert_tokens = old_tokens
        gm.expert_hits = old_hits
        gm.expert_misses = old_misses
        gm.expert_cpu_frac = old_cpu
        gm.in_prefill = old_prefill
    end
    return
end

function gpu_prefill!(gm::GPUModel, st::GPUState, tokens::AbstractVector{<:Integer}; on_token=nothing)
    isempty(tokens) && return Float32[]
    st.pos + length(tokens) <= gm.ctx || error("context full: $(st.pos) tokens in cache, prompt chunk $(length(tokens)), --ctx $(gm.ctx)")
    c = gm.m.cfg
    shortlist_note_tokens!(gm, tokens)
    # Batch prefill is only used for plain text positions before QSA starts selecting blocks.
    n_ple_layers = count(il -> has_layer_tensor(gm.m.w, il, "ple_key.weight"), 0:(c.n_layer - 1))
    batch_ok = gm.opts.chunk != 0 && !any(c.swa) && !(gm.opts.mtp_model != "") && n_ple_layers <= 1 &&
               length(tokens) >= gm.opts.short
    est = max(1, 4 * (2 * c.hc_n * c.n_embd + 4 * c.n_embd + c.n_head * c.head_dim +
                      c.n_ff_exp * 2 + 2 * c.idx_head_dim + c.ssm_d_inner))
    mem_cap = max(1, (192 << 20) ÷ est)
    opt_chunk = gm.opts.chunk_dynamic ? mem_cap : gm.opts.chunk
    max_chunk = max(1, min(opt_chunk, mem_cap))
    if c.idx_top_k > 0 && any(il -> il < c.n_layer && has_layer_tensor(gm.m.w, il, "indexer.k_proj.weight"), 0:(c.n_layer - 1))
        # positions where QSA selection starts: (pos+1) ÷ 4 > idx_top_k ÷ 4
        safe_last = 4 * (c.idx_top_k ÷ QSA_POOL) + (QSA_POOL - 2)
        batch_ok = batch_ok && st.pos <= safe_last
    end
    toks = Int[Int(t) for t in tokens]
    if !batch_ok || max_chunk <= 1
        gm.in_prefill = true
        mtp_on = gm.has_mtp && gm.opts.mtp > 0 && st.mtp !== nothing
        prev_r = nothing
        lastlogits = Float32[]
        for (i, t) in enumerate(toks)
            if mtp_on && prev_r !== nothing
                gpu_mtp_step!(gm, st.mtp, prev_r, t; head=false)
            end
            logits, r = gpu_step_h!(gm, st, t; prefill=true)
            lastlogits = logits
            prev_r = r
            on_token === nothing || on_token(1)
        end
        if mtp_on && !isempty(toks)
            st.last_hid = prev_r
            st.mtp.pos = max(st.pos - 1, 0)
            empty!(st.mtp.pend); empty!(st.mtp.pend_hids)
        end
        gm.in_prefill = false
        expert_settle_prompt!(gm)
        return lastlogits
    end
    gm.in_prefill = true
    lastlogits = Float32[]
    off = 1
    while off <= length(toks)
        rem = length(toks) - off + 1
        clen = min(max_chunk, rem)
        if c.idx_top_k > 0
            safe_last = 4 * (c.idx_top_k ÷ QSA_POOL) + (QSA_POOL - 2)
            room = safe_last - st.pos + 1
            if room <= 0
                # past the QSA selection threshold: finish token-by-token
                rest = toks[off:end]
                for t in rest
                    if gm.has_mtp && gm.opts.mtp > 0 && st.mtp !== nothing
                        gpu_mtp_step!(gm, st.mtp, st.last_hid, t; head=false)
                    end
                    lg, r = gpu_step_h!(gm, st, t; prefill=true)
                    lastlogits = lg
                    st.last_hid = r
                    on_token === nothing || on_token(1)
                end
                break
            end
            clen = min(clen, room)
        end
        chunk = toks[off:(off + clen - 1)]
        lastlogits = gpu_prefill_batch_chunk!(gm, st, chunk)
        on_token === nothing || on_token(clen)
        off += clen
    end
    gm.in_prefill = false
    if gm.has_mtp && gm.opts.mtp > 0 && st.mtp !== nothing
        st.mtp.pos = max(st.pos - 1, 0)
        empty!(st.mtp.pend); empty!(st.mtp.pend_hids)
    end
    expert_settle_prompt!(gm)
    return lastlogits
end

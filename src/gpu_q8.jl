# Q8_0 activation quantization + warp-per-row dp4a quantized GEMV kernels (backend-agnostic KA).
# Mirrors RustingStrata's CUDA integer GEMV path: each warp handles one row, lane l
# decodes 8 values of each 256-element super-block, and dots them with int8
# activations via dp4a. Falls back to the float fused kernel for other types.

@inline b8(src, o::Int) = Int(src[o + 1])
@inline b16(src, o::Int) = UInt16(b8(src, o)) | (UInt16(b8(src, o + 1)) << 8)
@inline b32(src, o::Int) = UInt32(b8(src, o)) | (UInt32(b8(src, o + 1)) << 8) |
                           (UInt32(b8(src, o + 2)) << 16) | (UInt32(b8(src, o + 3)) << 24)
@inline b8(p::Ptr{UInt8}, o::Int) = Int(unsafe_load(p + o))
@inline b16(p::Ptr{UInt8}, o::Int) = UInt16(unsafe_load(p + o)) | (UInt16(unsafe_load(p + o + 1)) << 8)
@inline b32(p::Ptr{UInt8}, o::Int) = UInt32(unsafe_load(p + o)) | (UInt32(unsafe_load(p + o + 1)) << 8) |
                                      (UInt32(unsafe_load(p + o + 2)) << 16) | (UInt32(unsafe_load(p + o + 3)) << 24)
@inline f16u(u::UInt16) = Float32(reinterpret(Float16, u))
@inline f16a(src, o::Int) = f16u(b16(src, o))

@inline function vsub4(a::UInt32, b::UInt32)
    H = UInt32(0x80808080)
    return ((a | H) - (b & UInt32(0x7f7f7f7f))) ⊻ ((a ⊻ ~b) & H)
end
@inline function vadd4(a::UInt32, b::UInt32)
    return ((a & UInt32(0x7f7f7f7f)) + (b & UInt32(0x7f7f7f7f))) ⊻ ((a ⊻ b) & UInt32(0x80808080))
end
@inline apply_signs(g::UInt32, s::UInt32) = begin
    n = (s * UInt32(0x00204081)) & UInt32(0x01010101)
    (g ⊻ (n * UInt32(0xff))) + n
end

function q8_gemv_supported(ty::GgmlType)
    return ty in (Q8_0, Q4K, Q6K, Q5K, IQ3S, IQ3XXS, IQ4XS, IQ2XXS, IQ2XS, IQ2S, IQ1M)
end
@inline q8_min_val(::Val{T}) where T = (T == 12 || T == 13)

@inline function k4_dm(src, b::Int, j::Int)
    dm = b32(src, b)
    w0 = b32(src, b + 4); w1 = b32(src, b + 8); w2 = b32(src, b + 12)
    sh = UInt32(8 * (j & 3))
    a = (w0 >> sh) & UInt32(255)
    c = (w1 >> sh) & UInt32(255)
    e = (w2 >> sh) & UInt32(255)
    s = j < 4 ? (a & UInt32(63)) : ((e & UInt32(15)) | ((a >> 6) << 4))
    mi = j < 4 ? (c & UInt32(63)) : ((e >> 4) | ((c >> 6) << 4))
    d = f16a(src, b) * Float32(s)
    m = f16u(UInt16(dm >> 16)) * Float32(mi)
    return d, m
end

@inline function pack4lut(kv4nl, b0::Int, b1::Int, b2::Int, b3::Int)
    v0 = UInt32(Int(kv4nl[(b0 & 15) + 1]) & 0xff)
    v1 = UInt32(Int(kv4nl[(b1 & 15) + 1]) & 0xff)
    v2 = UInt32(Int(kv4nl[(b2 & 15) + 1]) & 0xff)
    v3 = UInt32(Int(kv4nl[(b3 & 15) + 1]) & 0xff)
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24)
end

@inline function pack4_lut_hi(kv4nl, b0::Int, b1::Int, b2::Int, b3::Int)
    v0 = UInt32(Int(kv4nl[(b0 >> 4) + 1]) & 0xff)
    v1 = UInt32(Int(kv4nl[(b1 >> 4) + 1]) & 0xff)
    v2 = UInt32(Int(kv4nl[(b2 >> 4) + 1]) & 0xff)
    v3 = UInt32(Int(kv4nl[(b3 >> 4) + 1]) & 0xff)
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24)
end

@inline qi_get(::Val{8}, src, b::Int, sub::Int, tabs...) = begin # Q8_0
    p = b + 34 * (sub >> 2)
    q = p + 2 + (sub & 3) * 8
    (b32(src, q), b32(src, q + 4), f16a(src, p), 0.0f0)
end

@inline qi_get(::Val{12}, src, b::Int, sub::Int, tabs...) = begin # Q4_K
    e = sub * 8; j = e >> 6; h = (e >> 5) & 1; l = e & 31
    d, m = k4_dm(src, b, 2 * j + h)
    q = b + 16 + 32 * j + l
    sh = UInt32(4 * h)
    lo = (b32(src, q) >> sh) & UInt32(0x0f0f0f0f)
    hi = (b32(src, q + 4) >> sh) & UInt32(0x0f0f0f0f)
    (lo, hi, d, m)
end

@inline qi_get(::Val{13}, src, b::Int, sub::Int, tabs...) = begin # Q5_K
    e = sub * 8; j = e >> 6; h = (e >> 5) & 1; l = e & 31; bit = 2 * j + h
    d, m = k4_dm(src, b, bit)
    qh = b + 16 + l
    q = b + 48 + 32 * j + l
    sh = UInt32(4 * h); bsh = UInt32(bit)
    lo = ((b32(src, q) >> sh) & UInt32(0x0f0f0f0f)) | (((b32(src, qh) >> bsh) & UInt32(0x01010101)) << 4)
    hi = ((b32(src, q + 4) >> sh) & UInt32(0x0f0f0f0f)) | (((b32(src, qh + 4) >> bsh) & UInt32(0x01010101)) << 4)
    (lo, hi, d, m)
end

@inline qi_get(::Val{14}, src, b::Int, sub::Int, tabs...) = begin # Q6_K
    e = sub * 8; n = e >> 7; r = e & 127; qt = r >> 5; l = r & 31
    ql = b + 64 * n + (qt & 1) * 32 + l
    qh = b + 128 + 32 * n + l
    scb = Int(reinterpret(Int8, UInt8(b8(src, b + 192 + 8 * n + (l >> 4) + 2 * qt))))
    d = f16a(src, b + 208) * Float32(scb)
    l0 = b32(src, ql); l1 = b32(src, ql + 4)
    h0 = b32(src, qh); h1 = b32(src, qh + 4)
    ns = UInt32(4 * (qt >> 1)); hs = UInt32(2 * qt)
    a = ((l0 >> ns) & UInt32(0x0f0f0f0f)) | (((h0 >> hs) & UInt32(0x03030303)) << 4)
    c = ((l1 >> ns) & UInt32(0x0f0f0f0f)) | (((h1 >> hs) & UInt32(0x03030303)) << 4)
    (vsub4(a, UInt32(0x20202020)), vsub4(c, UInt32(0x20202020)), d, 0.0f0)
end

@inline qi_get(::Val{16}, src, b::Int, sub::Int, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) = begin # IQ2_XXS
    ib = sub >> 2; l = sub & 3
    aux = UInt32(b16(src, b + 6 + 8 * ib)) | (UInt32(b16(src, b + 8 + 8 * ib)) << 16)
    d = f16a(src, b) * (0.5f0 + Float32(aux >> 28)) * 0.25f0
    g = UInt64(iq2xxsg[b8(src, b + 2 + 8 * ib + l) + 1])
    sg = UInt32(ksigns[Int((aux >> (7 * l)) & 127) + 1])
    (apply_signs(UInt32(g & 0xffffffff), sg & UInt32(15)), apply_signs(UInt32(g >> 32), sg >> 4), d, 0.0f0)
end

@inline qi_get(::Val{17}, src, b::Int, sub::Int, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) = begin # IQ2_XS
    ib = sub >> 2; l = sub & 3
    q = Int(b16(src, b + 2 + 2 * (4 * ib + l)))
    g = UInt64(iq2xsg[(q & 511) + 1])
    sg = UInt32(ksigns[(q >> 9) + 1])
    sc = b8(src, b + 66 + ib)
    d = f16a(src, b) * (0.5f0 + Float32(l < 2 ? sc & 0xf : sc >> 4)) * 0.25f0
    (apply_signs(UInt32(g & 0xffffffff), sg & UInt32(15)), apply_signs(UInt32(g >> 32), sg >> 4), d, 0.0f0)
end

@inline qi_get(::Val{22}, src, b::Int, sub::Int, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) = begin # IQ2_S
    ib = sub >> 2; l = sub & 3
    idx = b8(src, b + 2 + 4 * ib + l) | ((b8(src, b + 66 + ib) << (8 - 2 * l)) & 0x300)
    g = UInt64(iq2sg[idx + 1])
    sg = UInt32(b8(src, b + 34 + 4 * ib + l))
    sc = b8(src, b + 74 + ib)
    d = f16a(src, b) * (0.5f0 + Float32(l < 2 ? sc & 0xf : sc >> 4)) * 0.25f0
    (apply_signs(UInt32(g & 0xffffffff), sg & UInt32(15)), apply_signs(UInt32(g >> 32), sg >> 4), d, 0.0f0)
end

@inline qi_get(::Val{18}, src, b::Int, sub::Int, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, signstab, kv4nl, tqlut) = begin # IQ3_XXS
    ib = sub >> 2; l = sub & 3
    aux = UInt32(b16(src, b + 66 + 4 * ib)) | (UInt32(b16(src, b + 68 + 4 * ib)) << 16)
    d = f16a(src, b) * (0.5f0 + Float32(aux >> 28)) * 0.5f0
    sg = UInt32(signstab[Int((aux >> (7 * l)) & 127) + 1])
    qq = Int(b16(src, b + 2 + 8 * ib + 2 * l))
    g1 = UInt32(iq3xxsg[(qq & 255) + 1]); g2 = UInt32(iq3xxsg[(qq >> 8) + 1])
    (apply_signs(g1, sg & UInt32(15)), apply_signs(g2, sg >> 4), d, 0.0f0)
end

@inline qi_get(::Val{21}, src, b::Int, sub::Int, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, signstab, kv4nl, tqlut) = begin # IQ3_S
    ib = sub >> 2; l = sub & 3
    hb = b8(src, b + 66 + ib)
    sg = UInt32(b8(src, b + 74 + 4 * ib + l))
    qq = Int(b16(src, b + 2 + 8 * ib + 2 * l))
    scv = Int((b8(src, b + 106 + ib ÷ 2) >> (4 * (ib & 1))) & 0xf)
    d = f16a(src, b) * Float32(1 + 2 * scv)
    g1 = UInt32(iq3sg[((qq & 255) | ((hb << (8 - 2 * l)) & 256)) + 1])
    g2 = UInt32(iq3sg[((qq >> 8) | ((hb << (7 - 2 * l)) & 256)) + 1])
    (apply_signs(g1, sg & UInt32(15)), apply_signs(g2, sg >> 4), d, 0.0f0)
end

@inline qi_get(::Val{23}, src, b::Int, sub::Int, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, signstab, kv4nl, tqlut) = begin # IQ4_XS
    ib = sub >> 2; r = (sub & 3) * 8
    d16 = b16(src, b)
    sh = Int(b16(src, b + 2))
    ls = Int(b8(src, b + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0xf
    ls |= ((sh >> (2 * ib)) & 3) << 4
    d = f16u(d16) * Float32(ls - 32)
    p = b + 8 + 16 * ib + (r & 15)
    if r < 16
        lo = pack4lut(kv4nl, b8(src, p), b8(src, p + 1), b8(src, p + 2), b8(src, p + 3))
        hi = pack4lut(kv4nl, b8(src, p + 4), b8(src, p + 5), b8(src, p + 6), b8(src, p + 7))
    else
        lo = pack4_lut_hi(kv4nl, b8(src, p), b8(src, p + 1), b8(src, p + 2), b8(src, p + 3))
        hi = pack4_lut_hi(kv4nl, b8(src, p + 4), b8(src, p + 5), b8(src, p + 6), b8(src, p + 7))
    end
    (lo, hi, d, 0.0f0)
end

@inline qi_get(::Val{29}, src, b::Int, sub::Int, iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) = begin # IQ1_M
    ib = sub >> 2; l = sub & 3
    s0 = Int(b16(src, b + 48)); s1 = Int(b16(src, b + 50)); s2 = Int(b16(src, b + 52)); s3 = Int(b16(src, b + 54))
    dbits = UInt16(((s0 >> 12) | ((s1 >> 8) & 0xf0) | ((s2 >> 4) & 0xf00) | (s3 & 0xf000)) & 0xffff)
    dd = f16u(dbits)
    sc = Int(b16(src, b + 48 + 2 * (ib >> 1)))
    qh = b8(src, b + 32 + 2 * ib + (l >> 1)) >> (4 * (l & 1))
    dl = dd * Float32(2 * ((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1)
    idx = b8(src, b + 4 * ib + l) | ((qh & 7) << 8)
    neg = (qh & 8) != 0
    g = UInt64(iq1s[idx + 1])
    d = dl * 0.125f0
    s = neg ? UInt32(0xffffffff) : UInt32(0x01010101)
    lo = vadd4((UInt32(g & 0xffffffff) << 3) & UInt32(0xf8f8f8f8), s)
    hi = vadd4((UInt32(g >> 32) << 3) & UInt32(0xf8f8f8f8), s)
    (lo, hi, d, 0.0f0)
end

@inline packed4_i8(qs, o::Int) = begin
    u = UInt32(qs[o + 1]) | (UInt32(qs[o + 2]) << 8) | (UInt32(qs[o + 3]) << 16) | (UInt32(qs[o + 4]) << 24)
    reinterpret(Int32, u)
end

@kernel function quant_q8_kernel!(qs, qd, x, cols::Int)
    g = Int(@index(Global)) - 1
    if g < cols ÷ 32
        base = g * 32
        mx = 0.0f0
        @inbounds for j in 0:31
            v = abs(x[base + j + 1])
            mx = max(mx, v)
        end
        d = mx / 127.0f0
        @inbounds qd[g + 1] = d
        inv = mx > 0.0f0 ? 127.0f0 / mx : 0.0f0
        @inbounds for j in 0:31
            xv = x[base + j + 1]
            q = round(Int32, xv * inv)
            q = clamp(q, Int32(-127), Int32(127))
            qs[base + j + 1] = UInt8(q & 0xff)
        end
    end
    return
end

@kernel function quant_q8_rows_kernel!(qs, qd, x, cols::Int, nt::Int)
    g = Int(@index(Global)) - 1
    nb = cols ÷ 32
    if g < nt * nb
        t = g ÷ nb
        b = g % nb
        base = t * cols + b * 32
        mx = 0.0f0
        @inbounds for j in 0:31
            mx = max(mx, abs(x[base + j + 1]))
        end
        d = mx / 127.0f0
        inv = mx > 0.0f0 ? 127.0f0 / mx : 0.0f0
        @inbounds qd[t * nb + b + 1] = d
        @inbounds for j in 0:31
            q = clamp(round(Int32, x[base + j + 1] * inv), Int32(-127), Int32(127))
            qs[base + j + 1] = UInt8(q & 0xff)
        end
    end
    return
end

@kernel function q8_matmul_grouped_kernel!(out, src, src_base::Int, qs, qd, idxs, idx_off::Int,
                                            rows::Int, cols::Int, mt::Int, out_rows::Int,
                                            out_off::Int, use_idx::Bool, rowbytes::Int, sbb::Int,
                                            scale::Float32, ::Val{T}, ::Val{B},
                                            iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                            ksigns, kv4nl, tqlut) where {T,B}
    gid = Int(@index(Global, Linear)) - 1
    tid = Int(@index(Local, Linear)) - 1
    block = gid ÷ 256
    warp = tid ÷ 32
    lane = tid & 31
    pair = block * 8 + warp
    ng = cld(mt, 8)
    total = rows * ng
    acc0 = 0.0f0; acc1 = 0.0f0; acc2 = 0.0f0; acc3 = 0.0f0
    acc4 = 0.0f0; acc5 = 0.0f0; acc6 = 0.0f0; acc7 = 0.0f0
    if pair < total
        row = pair ÷ ng
        grp = pair % ng
        r0 = grp * 8
        count = min(8, mt - r0)
        rbase = src_base + row * rowbytes
        for sb in 0:(cols ÷ 256 - 1)
            blk = rbase + sb * sbb
            lo, hi, d, mval = qi_get(Val(T), src, blk, lane, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                  iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
            ilo = reinterpret(Int32, lo); ihi = reinterpret(Int32, hi)
            xrel = sb * 256 + lane * 8
            qrel = sb * 8 + (lane >> 2) + 1
            if count > 0
                tk0 = use_idx ? Int(idxs[idx_off + r0 + 0 + 1]) : r0 + 0
                xb0 = tk0 * cols + xrel
                xq0_0 = packed4_i8(qs, xb0)
                xq1_0 = packed4_i8(qs, xb0 + 4)
                dx0 = qd[tk0 * (cols ÷ 32) + qrel]
                dot0 = device_dp4a(Val(B), ilo, xq0_0, device_dp4a(Val(B), ihi, xq1_0, Int32(0)))
                inc0 = d * dx0 * Float32(dot0)
                if q8_min_val(Val(T))
                    ones0 = Int32(0x01010101)
                    sx0 = device_dp4a(Val(B), ones0, xq0_0, device_dp4a(Val(B), ones0, xq1_0, Int32(0)))
                    inc0 -= mval * dx0 * Float32(sx0)
                end
                acc0 += inc0
            end
            if count > 1
                tk1 = use_idx ? Int(idxs[idx_off + r0 + 1 + 1]) : r0 + 1
                xb1 = tk1 * cols + xrel
                xq0_1 = packed4_i8(qs, xb1)
                xq1_1 = packed4_i8(qs, xb1 + 4)
                dx1 = qd[tk1 * (cols ÷ 32) + qrel]
                dot1 = device_dp4a(Val(B), ilo, xq0_1, device_dp4a(Val(B), ihi, xq1_1, Int32(0)))
                inc1 = d * dx1 * Float32(dot1)
                if q8_min_val(Val(T))
                    ones1 = Int32(0x01010101)
                    sx1 = device_dp4a(Val(B), ones1, xq0_1, device_dp4a(Val(B), ones1, xq1_1, Int32(0)))
                    inc1 -= mval * dx1 * Float32(sx1)
                end
                acc1 += inc1
            end
            if count > 2
                tk2 = use_idx ? Int(idxs[idx_off + r0 + 2 + 1]) : r0 + 2
                xb2 = tk2 * cols + xrel
                xq0_2 = packed4_i8(qs, xb2)
                xq1_2 = packed4_i8(qs, xb2 + 4)
                dx2 = qd[tk2 * (cols ÷ 32) + qrel]
                dot2 = device_dp4a(Val(B), ilo, xq0_2, device_dp4a(Val(B), ihi, xq1_2, Int32(0)))
                inc2 = d * dx2 * Float32(dot2)
                if q8_min_val(Val(T))
                    ones2 = Int32(0x01010101)
                    sx2 = device_dp4a(Val(B), ones2, xq0_2, device_dp4a(Val(B), ones2, xq1_2, Int32(0)))
                    inc2 -= mval * dx2 * Float32(sx2)
                end
                acc2 += inc2
            end
            if count > 3
                tk3 = use_idx ? Int(idxs[idx_off + r0 + 3 + 1]) : r0 + 3
                xb3 = tk3 * cols + xrel
                xq0_3 = packed4_i8(qs, xb3)
                xq1_3 = packed4_i8(qs, xb3 + 4)
                dx3 = qd[tk3 * (cols ÷ 32) + qrel]
                dot3 = device_dp4a(Val(B), ilo, xq0_3, device_dp4a(Val(B), ihi, xq1_3, Int32(0)))
                inc3 = d * dx3 * Float32(dot3)
                if q8_min_val(Val(T))
                    ones3 = Int32(0x01010101)
                    sx3 = device_dp4a(Val(B), ones3, xq0_3, device_dp4a(Val(B), ones3, xq1_3, Int32(0)))
                    inc3 -= mval * dx3 * Float32(sx3)
                end
                acc3 += inc3
            end
            if count > 4
                tk4 = use_idx ? Int(idxs[idx_off + r0 + 4 + 1]) : r0 + 4
                xb4 = tk4 * cols + xrel
                xq0_4 = packed4_i8(qs, xb4)
                xq1_4 = packed4_i8(qs, xb4 + 4)
                dx4 = qd[tk4 * (cols ÷ 32) + qrel]
                dot4 = device_dp4a(Val(B), ilo, xq0_4, device_dp4a(Val(B), ihi, xq1_4, Int32(0)))
                inc4 = d * dx4 * Float32(dot4)
                if q8_min_val(Val(T))
                    ones4 = Int32(0x01010101)
                    sx4 = device_dp4a(Val(B), ones4, xq0_4, device_dp4a(Val(B), ones4, xq1_4, Int32(0)))
                    inc4 -= mval * dx4 * Float32(sx4)
                end
                acc4 += inc4
            end
            if count > 5
                tk5 = use_idx ? Int(idxs[idx_off + r0 + 5 + 1]) : r0 + 5
                xb5 = tk5 * cols + xrel
                xq0_5 = packed4_i8(qs, xb5)
                xq1_5 = packed4_i8(qs, xb5 + 4)
                dx5 = qd[tk5 * (cols ÷ 32) + qrel]
                dot5 = device_dp4a(Val(B), ilo, xq0_5, device_dp4a(Val(B), ihi, xq1_5, Int32(0)))
                inc5 = d * dx5 * Float32(dot5)
                if q8_min_val(Val(T))
                    ones5 = Int32(0x01010101)
                    sx5 = device_dp4a(Val(B), ones5, xq0_5, device_dp4a(Val(B), ones5, xq1_5, Int32(0)))
                    inc5 -= mval * dx5 * Float32(sx5)
                end
                acc5 += inc5
            end
            if count > 6
                tk6 = use_idx ? Int(idxs[idx_off + r0 + 6 + 1]) : r0 + 6
                xb6 = tk6 * cols + xrel
                xq0_6 = packed4_i8(qs, xb6)
                xq1_6 = packed4_i8(qs, xb6 + 4)
                dx6 = qd[tk6 * (cols ÷ 32) + qrel]
                dot6 = device_dp4a(Val(B), ilo, xq0_6, device_dp4a(Val(B), ihi, xq1_6, Int32(0)))
                inc6 = d * dx6 * Float32(dot6)
                if q8_min_val(Val(T))
                    ones6 = Int32(0x01010101)
                    sx6 = device_dp4a(Val(B), ones6, xq0_6, device_dp4a(Val(B), ones6, xq1_6, Int32(0)))
                    inc6 -= mval * dx6 * Float32(sx6)
                end
                acc6 += inc6
            end
            if count > 7
                tk7 = use_idx ? Int(idxs[idx_off + r0 + 7 + 1]) : r0 + 7
                xb7 = tk7 * cols + xrel
                xq0_7 = packed4_i8(qs, xb7)
                xq1_7 = packed4_i8(qs, xb7 + 4)
                dx7 = qd[tk7 * (cols ÷ 32) + qrel]
                dot7 = device_dp4a(Val(B), ilo, xq0_7, device_dp4a(Val(B), ihi, xq1_7, Int32(0)))
                inc7 = d * dx7 * Float32(dot7)
                if q8_min_val(Val(T))
                    ones7 = Int32(0x01010101)
                    sx7 = device_dp4a(Val(B), ones7, xq0_7, device_dp4a(Val(B), ones7, xq1_7, Int32(0)))
                    inc7 -= mval * dx7 * Float32(sx7)
                end
                acc7 += inc7
            end
        end
        if count > 0
            v0 = acc0
            v0 += device_shfl_down(Val(B), v0, 16)
            v0 += device_shfl_down(Val(B), v0, 8)
            v0 += device_shfl_down(Val(B), v0, 4)
            v0 += device_shfl_down(Val(B), v0, 2)
            v0 += device_shfl_down(Val(B), v0, 1)
            if lane == 0
                @inbounds out[(r0 + 0) * out_rows + out_off + row + 1] = v0 * scale
            end
        end
        if count > 1
            v1 = acc1
            v1 += device_shfl_down(Val(B), v1, 16)
            v1 += device_shfl_down(Val(B), v1, 8)
            v1 += device_shfl_down(Val(B), v1, 4)
            v1 += device_shfl_down(Val(B), v1, 2)
            v1 += device_shfl_down(Val(B), v1, 1)
            if lane == 0
                @inbounds out[(r0 + 1) * out_rows + out_off + row + 1] = v1 * scale
            end
        end
        if count > 2
            v2 = acc2
            v2 += device_shfl_down(Val(B), v2, 16)
            v2 += device_shfl_down(Val(B), v2, 8)
            v2 += device_shfl_down(Val(B), v2, 4)
            v2 += device_shfl_down(Val(B), v2, 2)
            v2 += device_shfl_down(Val(B), v2, 1)
            if lane == 0
                @inbounds out[(r0 + 2) * out_rows + out_off + row + 1] = v2 * scale
            end
        end
        if count > 3
            v3 = acc3
            v3 += device_shfl_down(Val(B), v3, 16)
            v3 += device_shfl_down(Val(B), v3, 8)
            v3 += device_shfl_down(Val(B), v3, 4)
            v3 += device_shfl_down(Val(B), v3, 2)
            v3 += device_shfl_down(Val(B), v3, 1)
            if lane == 0
                @inbounds out[(r0 + 3) * out_rows + out_off + row + 1] = v3 * scale
            end
        end
        if count > 4
            v4 = acc4
            v4 += device_shfl_down(Val(B), v4, 16)
            v4 += device_shfl_down(Val(B), v4, 8)
            v4 += device_shfl_down(Val(B), v4, 4)
            v4 += device_shfl_down(Val(B), v4, 2)
            v4 += device_shfl_down(Val(B), v4, 1)
            if lane == 0
                @inbounds out[(r0 + 4) * out_rows + out_off + row + 1] = v4 * scale
            end
        end
        if count > 5
            v5 = acc5
            v5 += device_shfl_down(Val(B), v5, 16)
            v5 += device_shfl_down(Val(B), v5, 8)
            v5 += device_shfl_down(Val(B), v5, 4)
            v5 += device_shfl_down(Val(B), v5, 2)
            v5 += device_shfl_down(Val(B), v5, 1)
            if lane == 0
                @inbounds out[(r0 + 5) * out_rows + out_off + row + 1] = v5 * scale
            end
        end
        if count > 6
            v6 = acc6
            v6 += device_shfl_down(Val(B), v6, 16)
            v6 += device_shfl_down(Val(B), v6, 8)
            v6 += device_shfl_down(Val(B), v6, 4)
            v6 += device_shfl_down(Val(B), v6, 2)
            v6 += device_shfl_down(Val(B), v6, 1)
            if lane == 0
                @inbounds out[(r0 + 6) * out_rows + out_off + row + 1] = v6 * scale
            end
        end
        if count > 7
            v7 = acc7
            v7 += device_shfl_down(Val(B), v7, 16)
            v7 += device_shfl_down(Val(B), v7, 8)
            v7 += device_shfl_down(Val(B), v7, 4)
            v7 += device_shfl_down(Val(B), v7, 2)
            v7 += device_shfl_down(Val(B), v7, 1)
            if lane == 0
                @inbounds out[(r0 + 7) * out_rows + out_off + row + 1] = v7 * scale
            end
        end
    end
    return
end

@kernel function q8_gemv_rows_kernel!(out, src, src_base::Int, qs, qd, ids, nsel::Int,
                                       cols::Int, rowbytes::Int, sbb::Int, scale::Float32,
                                       xq_off::Int, out_off::Int,
                                       ::Val{T}, ::Val{B},
                                       iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                       ksigns, kv4nl, tqlut) where {T,B}
    gid = Int(@index(Global, Linear)) - 1
    tid = Int(@index(Local, Linear)) - 1
    block = gid ÷ 256
    warp = tid ÷ 32
    lane = tid & 31
    pair = block * 8 + warp
    red = @localmem Float32 (256,)
    acc = 0.0f0
    if pair < nsel
        row = Int(ids[pair + 1])
        rbase = src_base + row * rowbytes
        for s in 0:(cols ÷ 256 - 1)
            blk = rbase + s * sbb
            lo, hi, d, m = qi_get(Val(T), src, blk, lane, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                  iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
            xoff = xq_off + s * 256 + lane * 8
            xq0 = packed4_i8(qs, xoff)
            xq1 = packed4_i8(qs, xoff + 4)
            dx = qd[s * 8 + (lane >> 2) + 1]
            ilo = reinterpret(Int32, lo); ihi = reinterpret(Int32, hi)
            dot = device_dp4a(Val(B), ilo, xq0, device_dp4a(Val(B), ihi, xq1, Int32(0)))
            acc += d * dx * Float32(dot)
            if q8_min_val(Val(T))
                ones = Int32(0x01010101)
                sx = device_dp4a(Val(B), ones, xq0, device_dp4a(Val(B), ones, xq1, Int32(0)))
                acc -= m * dx * Float32(sx)
            end
        end
    end
    red[tid + 1] = acc
    @synchronize()
    if lane == 0 && pair < nsel
        tot = 0.0f0
        @inbounds for j in 0:31
            tot += red[warp * 32 + j + 1]
        end
        @inbounds out[out_off + pair + 1] = tot * scale
    end
    return
end

@kernel function q8_matmul_kernel!(out, src, src_base::Int, qs, qd, idxs, idx_off::Int,
                                   rows::Int, cols::Int, mt::Int, out_rows::Int,
                                   out_off::Int, use_idx::Bool, rowbytes::Int, sbb::Int,
                                   scale::Float32, ::Val{T}, ::Val{B},
                                   iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                   ksigns, kv4nl, tqlut) where {T,B}
    gid = Int(@index(Global, Linear)) - 1
    tid = Int(@index(Local, Linear)) - 1
    block = gid ÷ 256
    warp = tid ÷ 32
    lane = tid & 31
    pair = block * 8 + warp
    total = rows * mt
    red = @localmem Float32 (256,)
    acc = 0.0f0
    row = -1
    r = 0
    if pair < total
        r = pair ÷ rows
        row = pair % rows
        tok = use_idx ? Int(idxs[idx_off + r + 1]) : r
        qbase = tok * cols
        dbase = tok * (cols ÷ 32)
        rbase = src_base + row * rowbytes
        for s in 0:(cols ÷ 256 - 1)
            blk = rbase + s * sbb
            lo, hi, d, m = qi_get(Val(T), src, blk, lane, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                  iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
            xoff = qbase + s * 256 + lane * 8
            xq0 = packed4_i8(qs, xoff)
            xq1 = packed4_i8(qs, xoff + 4)
            dx = qd[dbase + s * 8 + (lane >> 2) + 1]
            ilo = reinterpret(Int32, lo); ihi = reinterpret(Int32, hi)
            dot = device_dp4a(Val(B), ilo, xq0, device_dp4a(Val(B), ihi, xq1, Int32(0)))
            acc += d * dx * Float32(dot)
            if q8_min_val(Val(T))
                ones = Int32(0x01010101)
                sx = device_dp4a(Val(B), ones, xq0, device_dp4a(Val(B), ones, xq1, Int32(0)))
                acc -= m * dx * Float32(sx)
            end
        end
    end
    red[tid + 1] = acc
    @synchronize()
    if lane == 0 && pair < total
        tot = 0.0f0
        @inbounds for j in 0:31
            tot += red[warp * 32 + j + 1]
        end
        @inbounds out[r * out_rows + out_off + row + 1] = tot * scale
    end
    return
end

@kernel function q8_gemv_kernel!(out, src, src_base::Int, qs, qd, rows::Int, cols::Int,
                                 rowbytes::Int, sbb::Int, scale::Float32, ::Val{T}, ::Val{B},
                                 iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                 ksigns, kv4nl, tqlut) where {T,B}
    gid = Int(@index(Global, Linear)) - 1
    tid = Int(@index(Local, Linear)) - 1
    block = gid ÷ 256
    warp = tid ÷ 32
    lane = tid & 31
    row = block * 8 + warp
    red = @localmem Float32 (256,)
    acc = 0.0f0
    if row < rows
        rbase = src_base + row * rowbytes
        for s in 0:(cols ÷ 256 - 1)
            blk = rbase + s * sbb
            lo, hi, d, m = qi_get(Val(T), src, blk, lane, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                  iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
            xoff = s * 256 + lane * 8
            xq0 = packed4_i8(qs, xoff)
            xq1 = packed4_i8(qs, xoff + 4)
            dx = qd[s * 8 + (lane >> 2) + 1]
            ilo = reinterpret(Int32, lo); ihi = reinterpret(Int32, hi)
            dot = device_dp4a(Val(B), ilo, xq0, device_dp4a(Val(B), ihi, xq1, Int32(0)))
            acc += d * dx * Float32(dot)
            if q8_min_val(Val(T))
                ones = Int32(0x01010101)
                sx = device_dp4a(Val(B), ones, xq0, device_dp4a(Val(B), ones, xq1, Int32(0)))
                acc -= m * dx * Float32(sx)
            end
        end
    end
    red[tid + 1] = acc
    @synchronize()
    if lane == 0 && row < rows
        tot = 0.0f0
        @inbounds for j in 0:31
            tot += red[warp * 32 + j + 1]
        end
        @inbounds out[row + 1] = tot * scale
    end
    return
end


# --- Native Julia CPU Q8 expert kernels (AVX-VNNI when available) ---
# The KA CPU backend goes through PoCL/SPIR-V, whose bundled x86 target here is
# AVX2-only. Calling the hot expert path as ordinary Julia host functions lets
# LLVM use the host CPU's AVX-VNNI directly (verified VEX vpdpbusd emission).
@inline function vdot16_vnni(lo0::UInt32, hi0::UInt32, lo1::UInt32, hi1::UInt32,
                             q0::UInt32, q1::UInt32, q2::UInt32, q3::UInt32)
    Base.llvmcall("""
        %a0 = insertelement <4 x i32> undef, i32 %0, i32 0
        %a1 = insertelement <4 x i32> %a0, i32 %1, i32 1
        %a2 = insertelement <4 x i32> %a1, i32 %2, i32 2
        %a3 = insertelement <4 x i32> %a2, i32 %3, i32 3
        %wa = xor <4 x i32> %a3, <i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>
        %b0 = insertelement <4 x i32> undef, i32 %4, i32 0
        %b1 = insertelement <4 x i32> %b0, i32 %5, i32 1
        %b2 = insertelement <4 x i32> %b1, i32 %6, i32 2
        %b3 = insertelement <4 x i32> %b2, i32 %7, i32 3
        %z0 = insertelement <4 x i32> undef, i32 0, i32 0
        %z1 = insertelement <4 x i32> %z0, i32 0, i32 1
        %z2 = insertelement <4 x i32> %z1, i32 0, i32 2
        %z3 = insertelement <4 x i32> %z2, i32 0, i32 3
        %r = call <4 x i32> @llvm.x86.avx512.vpdpbusd.128(<4 x i32> %z3, <4 x i32> %wa, <4 x i32> %b3)
        %e0 = extractelement <4 x i32> %r, i32 0
        %e1 = extractelement <4 x i32> %r, i32 1
        %e2 = extractelement <4 x i32> %r, i32 2
        %e3 = extractelement <4 x i32> %r, i32 3
        %s0 = add i32 %e0, %e1
        %s1 = add i32 %e2, %e3
        %s = add i32 %s0, %s1
        ret i32 %s
    """, Int32, Tuple{UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,UInt32},
        lo0, hi0, lo1, hi1, q0, q1, q2, q3)
end

const CPU_VNNI_CACHE = Ref{Union{Nothing,Bool}}(nothing)

function cpu_has_avx_vnni()
    v = CPU_VNNI_CACHE[]
    v === nothing || return v
    ok = false
    if Sys.ARCH === :x86_64
        try
            info = read("/proc/cpuinfo", String)
            ok = occursin(r"\bavx_vnni\b", info)
        catch
            ok = false
        end
    end
    CPU_VNNI_CACHE[] = ok
    return ok
end

@inline function native_dot16(::Val{VN}, lo0::UInt32, hi0::UInt32, lo1::UInt32, hi1::UInt32,
                              q0::UInt32, q1::UInt32, q2::UInt32, q3::UInt32,
                              ::Val{MINSUB}) where {VN,MINSUB}
    if VN
        qsum = vsum16_packed(q0, q1, q2, q3)
        raw = vdot16_vnni(lo0, hi0, lo1, hi1, q0, q1, q2, q3)
        return raw - 128 * qsum, qsum
    else
        qsum = MINSUB ? vsum16_packed(q0, q1, q2, q3) : Int32(0)
        return vdot16_packed(lo0, hi0, lo1, hi1, q0, q1, q2, q3), qsum
    end
end

function native_quant_q8_rows_packed!(qw::Vector{UInt32}, qd::Vector{Float32},
                                      x::Vector{Float32}, cols::Int, nt::Int)
    nb = cols ÷ 32
    words = cols ÷ 4
    @inbounds for t in 0:(nt - 1)
        for b in 0:(nb - 1)
            base = t * cols + b * 32
            mx = 0.0f0
            @simd for j in 0:31
                mx = max(mx, abs(x[base + j + 1]))
            end
            d = mx / 127.0f0
            inv = mx > 0.0f0 ? 127.0f0 / mx : 0.0f0
            qd[t * nb + b + 1] = d
            qbase = t * words + b * 8
            w = UInt32(0)
            for j in 0:31
                q = clamp(round(Int32, x[base + j + 1] * inv), Int32(-127), Int32(127))
                w |= UInt32(q & 0xff) << (8 * (j & 3))
                if (j & 3) == 3
                    qw[qbase + (j >> 2) + 1] = w
                    w = UInt32(0)
                end
            end
        end
    end
    return
end

@inline function native_q8_row_dot(::Val{T}, ::Val{VN}, ptr::Ptr{UInt8}, base::Int,
                                   qw::Vector{UInt32}, qd::Vector{Float32}, tok::Int,
                                   cols::Int, nd::Int, tabs...) where {T,VN}
    acc = 0.0f0
    xbase = tok * (cols ÷ 4)
    dbase = tok * nd
    nsuper = cols ÷ 256
    sbbytes = (256 ÷ block_elems_launch(T)) * block_bytes_launch(T)
    minsub = Val(T == 12 || T == 13)
    @inbounds for s in 0:(nsuper - 1)
        sbase = base + s * sbbytes
        for sub in 0:2:30
            lo0, hi0, d, m = qi_get(Val(T), ptr, sbase, sub, tabs...)
            lo1, hi1, d1, m1 = qi_get(Val(T), ptr, sbase, sub + 1, tabs...)
            woff = xbase + s * 64 + sub * 2
            q0 = qw[woff + 1]; q1 = qw[woff + 2]
            q2 = qw[woff + 3]; q3 = qw[woff + 4]
            dx = qd[dbase + s * 8 + (sub >> 2) + 1]
            dot, qsum = native_dot16(Val(VN), lo0, hi0, lo1, hi1, q0, q1, q2, q3, minsub)
            acc += d * dx * Float32(dot)
            if T == 12 || T == 13
                acc -= m * dx * Float32(qsum)
            end
        end
    end
    return acc
end

@inline function native_acc_pair(acc::Float32, ::Val{VN}, ::Val{T}, lo0::UInt32, hi0::UInt32,
                                 lo1::UInt32, hi1::UInt32, d::Float32, m::Float32,
                                 q0::UInt32, q1::UInt32, q2::UInt32, q3::UInt32,
                                 dx::Float32) where {VN,T}
    dot, qsum = native_dot16(Val(VN), lo0, hi0, lo1, hi1, q0, q1, q2, q3, Val(T == 12 || T == 13))
    acc += d * dx * Float32(dot)
    if T == 12 || T == 13
        acc -= m * dx * Float32(qsum)
    end
    return acc
end

@inline function _b32p(p::Ptr{UInt8}, o::Int)
    return unsafe_load(Ptr{UInt32}(p + o))
end
@inline function _b16p(p::Ptr{UInt8}, o::Int)
    return unsafe_load(Ptr{UInt16}(p + o))
end

function native_q8_row_dot(::Val{12}, ::Val{VN}, ptr::Ptr{UInt8}, base::Int,
                            qw::Vector{UInt32}, qd::Vector{Float32}, tok::Int,
                            cols::Int, nd::Int, tabs...) where {VN} # Q4_K
    acc = 0.0f0
    xbase = tok * (cols ÷ 4); dbase = tok * nd
    sbb = 144
    @inbounds for s in 0:(cols ÷ 256 - 1)
        b = base + s * sbb
        dm = _b32p(ptr, b); w0 = _b32p(ptr, b + 4); w1 = _b32p(ptr, b + 8); w2 = _b32p(ptr, b + 12)
        d16 = f16u(UInt16(dm & UInt32(0xffff)))
        m16 = f16u(UInt16((dm >> 16) & UInt32(0xffff)))
        for j in 0:3, h in 0:1
            qbit = 2 * j + h
            sh = UInt32(8 * (qbit & 3))
            a = (w0 >> sh) & UInt32(255); c = (w1 >> sh) & UInt32(255); e = (w2 >> sh) & UInt32(255)
            if qbit < 4
                sc = a & UInt32(63); mi = c & UInt32(63)
            else
                sc = (e & UInt32(15)) | ((a >> 6) << 4)
                mi = (e >> 4) | ((c >> 6) << 4)
            end
            d = d16 * Float32(sc); m = m16 * Float32(mi)
            sh4 = UInt32(4 * h)
            dx = qd[dbase + s * 8 + j * 2 + h + 1]
            for pp in 0:1
                ql = b + 16 + 32 * j + 16 * pp
                q0 = (qw[xbase + s * 64 + j * 16 + h * 8 + pp * 4 + 1])
                q1 = (qw[xbase + s * 64 + j * 16 + h * 8 + pp * 4 + 2])
                q2 = (qw[xbase + s * 64 + j * 16 + h * 8 + pp * 4 + 3])
                q3 = (qw[xbase + s * 64 + j * 16 + h * 8 + pp * 4 + 4])
                u0 = _b32p(ptr, ql); u1 = _b32p(ptr, ql + 4); u2 = _b32p(ptr, ql + 8); u3 = _b32p(ptr, ql + 12)
                lo0 = (u0 >> sh4) & UInt32(0x0f0f0f0f); hi0 = (u1 >> sh4) & UInt32(0x0f0f0f0f)
                lo1 = (u2 >> sh4) & UInt32(0x0f0f0f0f); hi1 = (u3 >> sh4) & UInt32(0x0f0f0f0f)
                acc = native_acc_pair(acc, Val(VN), Val(12), lo0, hi0, lo1, hi1, d, m, q0, q1, q2, q3, dx)
            end
        end
    end
    return acc
end

function native_q8_row_dot(::Val{14}, ::Val{VN}, ptr::Ptr{UInt8}, base::Int,
                            qw::Vector{UInt32}, qd::Vector{Float32}, tok::Int,
                            cols::Int, nd::Int, tabs...) where {VN} # Q6_K
    acc = 0.0f0
    xbase = tok * (cols ÷ 4); dbase = tok * nd
    sbb = 210
    @inbounds for s in 0:(cols ÷ 256 - 1)
        b = base + s * sbb
        dbase16 = f16u(_b16p(ptr, b + 208))
        for n in 0:1, qt in 0:3
            ns = UInt32(4 * (qt >> 1)); hs = UInt32(2 * qt)
            dx = qd[dbase + s * 8 + n * 4 + qt + 1]
            for lpair in 0:1
                l = 16 * lpair
                scb = Int(reinterpret(Int8, unsafe_load(ptr + b + 192 + 8 * n + lpair + 2 * qt)))
                d = dbase16 * Float32(scb)
                ql = b + 64 * n + (qt & 1) * 32 + l
                qh = b + 128 + 32 * n + l
                wb = xbase + s * 64 + (n * 16 + qt * 4 + lpair * 2) * 2
                q0 = qw[wb + 1]; q1 = qw[wb + 2]; q2 = qw[wb + 3]; q3 = qw[wb + 4]
                l0 = _b32p(ptr, ql); l1 = _b32p(ptr, ql + 4); l2 = _b32p(ptr, ql + 8); l3 = _b32p(ptr, ql + 12)
                h0 = _b32p(ptr, qh); h1 = _b32p(ptr, qh + 4); h2 = _b32p(ptr, qh + 8); h3 = _b32p(ptr, qh + 12)
                a0 = ((l0 >> ns) & UInt32(0x0f0f0f0f)) | (((h0 >> hs) & UInt32(0x03030303)) << 4)
                c0 = ((l1 >> ns) & UInt32(0x0f0f0f0f)) | (((h1 >> hs) & UInt32(0x03030303)) << 4)
                a1 = ((l2 >> ns) & UInt32(0x0f0f0f0f)) | (((h2 >> hs) & UInt32(0x03030303)) << 4)
                c1 = ((l3 >> ns) & UInt32(0x0f0f0f0f)) | (((h3 >> hs) & UInt32(0x03030303)) << 4)
                lo0 = vsub4(a0, UInt32(0x20202020)); hi0 = vsub4(c0, UInt32(0x20202020))
                lo1 = vsub4(a1, UInt32(0x20202020)); hi1 = vsub4(c1, UInt32(0x20202020))
                acc = native_acc_pair(acc, Val(VN), Val(14), lo0, hi0, lo1, hi1, d, 0.0f0, q0, q1, q2, q3, dx)
            end
        end
    end
    return acc
end

@inline function native_iq_tables(tabs)
    iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut = tabs
    return iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut
end

function native_q8_row_dot(::Val{16}, ::Val{VN}, ptr::Ptr{UInt8}, base::Int,
                            qw::Vector{UInt32}, qd::Vector{Float32}, tok::Int,
                            cols::Int, nd::Int,
                            iq1s::Vector{UInt64}, iq2xsg::Vector{UInt64}, iq2xxsg::Vector{UInt64},
                            iq2sg::Vector{UInt64}, iq3xxsg::Vector{UInt32}, iq3sg::Vector{UInt32},
                            ksigns::Vector{UInt8}, kv4nl::Vector{Int8}, tqlut::Vector{Float32}) where {VN} # IQ2_XXS
    acc = 0.0f0
    xbase = tok * (cols ÷ 4); dbase = tok * nd
    sbb = 66
    @inbounds for s in 0:(cols ÷ 256 - 1)
        b = base + s * sbb
        f16 = f16u(_b16p(ptr, b))
        for ib in 0:7
            aux = UInt32(_b16p(ptr, b + 6 + 8 * ib)) | (UInt32(_b16p(ptr, b + 8 + 8 * ib)) << 16)
            d = f16 * (0.5f0 + Float32(aux >> 28)) * 0.25f0
            dx = qd[dbase + s * 8 + ib + 1]
            for lpair in 0:1
                l = 2 * lpair
                wb = xbase + s * 64 + ib * 8 + lpair * 4
                q0 = qw[wb + 1]; q1 = qw[wb + 2]; q2 = qw[wb + 3]; q3 = qw[wb + 4]
                g0 = UInt64(iq2xxsg[Int(unsafe_load(ptr + b + 2 + 8 * ib + l)) + 1])
                sg0 = UInt32(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                lo0 = apply_signs(UInt32(g0 & 0xffffffff), sg0 & UInt32(15))
                hi0 = apply_signs(UInt32(g0 >> 32), sg0 >> 4)
                g1 = UInt64(iq2xxsg[Int(unsafe_load(ptr + b + 2 + 8 * ib + l + 1)) + 1])
                sg1 = UInt32(ksigns[Int((aux >> (7 * (l + 1))) & 127) + 1])
                lo1 = apply_signs(UInt32(g1 & 0xffffffff), sg1 & UInt32(15))
                hi1 = apply_signs(UInt32(g1 >> 32), sg1 >> 4)
                acc = native_acc_pair(acc, Val(VN), Val(16), lo0, hi0, lo1, hi1, d, 0.0f0, q0, q1, q2, q3, dx)
            end
        end
    end
    return acc
end

function native_q8_row_dot(::Val{18}, ::Val{VN}, ptr::Ptr{UInt8}, base::Int,
                            qw::Vector{UInt32}, qd::Vector{Float32}, tok::Int,
                            cols::Int, nd::Int,
                            iq1s::Vector{UInt64}, iq2xsg::Vector{UInt64}, iq2xxsg::Vector{UInt64},
                            iq2sg::Vector{UInt64}, iq3xxsg::Vector{UInt32}, iq3sg::Vector{UInt32},
                            ksigns::Vector{UInt8}, kv4nl::Vector{Int8}, tqlut::Vector{Float32}) where {VN} # IQ3_XXS
    acc = 0.0f0
    xbase = tok * (cols ÷ 4); dbase = tok * nd
    sbb = 98
    @inbounds for s in 0:(cols ÷ 256 - 1)
        b = base + s * sbb
        f16 = f16u(_b16p(ptr, b))
        for ib in 0:7
            aux = UInt32(_b16p(ptr, b + 66 + 4 * ib)) | (UInt32(_b16p(ptr, b + 68 + 4 * ib)) << 16)
            d = f16 * (0.5f0 + Float32(aux >> 28)) * 0.5f0
            dx = qd[dbase + s * 8 + ib + 1]
            for lpair in 0:1
                l = 2 * lpair
                wb = xbase + s * 64 + ib * 8 + lpair * 4
                q0 = qw[wb + 1]; q1 = qw[wb + 2]; q2 = qw[wb + 3]; q3 = qw[wb + 4]
                sg0 = UInt32(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                qq0 = Int(_b16p(ptr, b + 2 + 8 * ib + 2 * l))
                g10 = UInt32(iq3xxsg[(qq0 & 255) + 1]); g20 = UInt32(iq3xxsg[(qq0 >> 8) + 1])
                lo0 = apply_signs(g10, sg0 & UInt32(15)); hi0 = apply_signs(g20, sg0 >> 4)
                sg1 = UInt32(ksigns[Int((aux >> (7 * (l + 1))) & 127) + 1])
                qq1 = Int(_b16p(ptr, b + 2 + 8 * ib + 2 * (l + 1)))
                g11 = UInt32(iq3xxsg[(qq1 & 255) + 1]); g21 = UInt32(iq3xxsg[(qq1 >> 8) + 1])
                lo1 = apply_signs(g11, sg1 & UInt32(15)); hi1 = apply_signs(g21, sg1 >> 4)
                acc = native_acc_pair(acc, Val(VN), Val(18), lo0, hi0, lo1, hi1, d, 0.0f0, q0, q1, q2, q3, dx)
            end
        end
    end
    return acc
end

function native_q8_row_dot(::Val{21}, ::Val{VN}, ptr::Ptr{UInt8}, base::Int,
                            qw::Vector{UInt32}, qd::Vector{Float32}, tok::Int,
                            cols::Int, nd::Int,
                            iq1s::Vector{UInt64}, iq2xsg::Vector{UInt64}, iq2xxsg::Vector{UInt64},
                            iq2sg::Vector{UInt64}, iq3xxsg::Vector{UInt32}, iq3sg::Vector{UInt32},
                            ksigns::Vector{UInt8}, kv4nl::Vector{Int8}, tqlut::Vector{Float32}) where {VN} # IQ3_S
    acc = 0.0f0
    xbase = tok * (cols ÷ 4); dbase = tok * nd
    sbb = 110
    @inbounds for s in 0:(cols ÷ 256 - 1)
        b = base + s * sbb
        f16 = f16u(_b16p(ptr, b))
        for ib in 0:7
            hb = Int(unsafe_load(ptr + b + 66 + ib))
            scv = Int((unsafe_load(ptr + b + 106 + (ib >> 1)) >> (4 * (ib & 1))) & 0xf)
            d = f16 * Float32(1 + 2 * scv)
            dx = qd[dbase + s * 8 + ib + 1]
            for lpair in 0:1
                l = 2 * lpair
                wb = xbase + s * 64 + ib * 8 + lpair * 4
                q0 = qw[wb + 1]; q1 = qw[wb + 2]; q2 = qw[wb + 3]; q3 = qw[wb + 4]
                sg0 = UInt32(unsafe_load(ptr + b + 74 + 4 * ib + l))
                qq0 = Int(_b16p(ptr, b + 2 + 8 * ib + 2 * l))
                g10 = UInt32(iq3sg[((qq0 & 255) | ((hb << (8 - 2 * l)) & 256)) + 1])
                g20 = UInt32(iq3sg[((qq0 >> 8) | ((hb << (7 - 2 * l)) & 256)) + 1])
                lo0 = apply_signs(g10, sg0 & UInt32(15)); hi0 = apply_signs(g20, sg0 >> 4)
                sg1 = UInt32(unsafe_load(ptr + b + 74 + 4 * ib + l + 1))
                qq1 = Int(_b16p(ptr, b + 2 + 8 * ib + 2 * (l + 1)))
                g11 = UInt32(iq3sg[((qq1 & 255) | ((hb << (8 - 2 * (l + 1))) & 256)) + 1])
                g21 = UInt32(iq3sg[((qq1 >> 8) | ((hb << (7 - 2 * (l + 1))) & 256)) + 1])
                lo1 = apply_signs(g11, sg1 & UInt32(15)); hi1 = apply_signs(g21, sg1 >> 4)
                acc = native_acc_pair(acc, Val(VN), Val(21), lo0, hi0, lo1, hi1, d, 0.0f0, q0, q1, q2, q3, dx)
            end
        end
    end
    return acc
end

function native_q8_row_dot(::Val{23}, ::Val{VN}, ptr::Ptr{UInt8}, base::Int,
                            qw::Vector{UInt32}, qd::Vector{Float32}, tok::Int,
                            cols::Int, nd::Int,
                            iq1s::Vector{UInt64}, iq2xsg::Vector{UInt64}, iq2xxsg::Vector{UInt64},
                            iq2sg::Vector{UInt64}, iq3xxsg::Vector{UInt32}, iq3sg::Vector{UInt32},
                            ksigns::Vector{UInt8}, kv4nl::Vector{Int8}, tqlut::Vector{Float32}) where {VN} # IQ4_XS
    acc = 0.0f0
    xbase = tok * (cols ÷ 4); dbase = tok * nd
    sbb = 136
    @inbounds for s in 0:(cols ÷ 256 - 1)
        b = base + s * sbb
        dbase16 = f16u(_b16p(ptr, b))
        sh = Int(_b16p(ptr, b + 2))
        for ib in 0:7
            ls = Int((unsafe_load(ptr + b + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0xf)
            ls |= ((sh >> (2 * ib)) & 3) << 4
            d = dbase16 * Float32(ls - 32)
            dx = qd[dbase + s * 8 + ib + 1]
            p0 = b + 8 + 16 * ib
            for lpair in 0:1
                wb = xbase + s * 64 + ib * 8 + lpair * 4
                q0 = qw[wb + 1]; q1 = qw[wb + 2]; q2 = qw[wb + 3]; q3 = qw[wb + 4]
                if lpair == 0
                    lo0 = pack4lut(kv4nl, Int(unsafe_load(ptr+p0)), Int(unsafe_load(ptr+p0+1)), Int(unsafe_load(ptr+p0+2)), Int(unsafe_load(ptr+p0+3)))
                    hi0 = pack4lut(kv4nl, Int(unsafe_load(ptr+p0+4)), Int(unsafe_load(ptr+p0+5)), Int(unsafe_load(ptr+p0+6)), Int(unsafe_load(ptr+p0+7)))
                    lo1 = pack4lut(kv4nl, Int(unsafe_load(ptr+p0+8)), Int(unsafe_load(ptr+p0+9)), Int(unsafe_load(ptr+p0+10)), Int(unsafe_load(ptr+p0+11)))
                    hi1 = pack4lut(kv4nl, Int(unsafe_load(ptr+p0+12)), Int(unsafe_load(ptr+p0+13)), Int(unsafe_load(ptr+p0+14)), Int(unsafe_load(ptr+p0+15)))
                else
                    lo0 = pack4_lut_hi(kv4nl, Int(unsafe_load(ptr+p0)), Int(unsafe_load(ptr+p0+1)), Int(unsafe_load(ptr+p0+2)), Int(unsafe_load(ptr+p0+3)))
                    hi0 = pack4_lut_hi(kv4nl, Int(unsafe_load(ptr+p0+4)), Int(unsafe_load(ptr+p0+5)), Int(unsafe_load(ptr+p0+6)), Int(unsafe_load(ptr+p0+7)))
                    lo1 = pack4_lut_hi(kv4nl, Int(unsafe_load(ptr+p0+8)), Int(unsafe_load(ptr+p0+9)), Int(unsafe_load(ptr+p0+10)), Int(unsafe_load(ptr+p0+11)))
                    hi1 = pack4_lut_hi(kv4nl, Int(unsafe_load(ptr+p0+12)), Int(unsafe_load(ptr+p0+13)), Int(unsafe_load(ptr+p0+14)), Int(unsafe_load(ptr+p0+15)))
                end
                acc = native_acc_pair(acc, Val(VN), Val(23), lo0, hi0, lo1, hi1, d, 0.0f0, q0, q1, q2, q3, dx)
            end
        end
    end
    return acc
end

function native_moe_gateup!(act::Vector{Float32}, gptrs, uptrs, qw::Vector{UInt32},
                            qd::Vector{Float32}, tokidx, rows::Int, cols::Int,
                            rowbytes::Int, nd::Int, scale::Float32, ::Val{T}, ::Val{VN},
                            tabs...) where {T,VN}
    m = length(tokidx)
    nout = m * rows
    Threads.@threads for idx in 1:nout
        r = (idx - 1) ÷ rows + 1
        row = (idx - 1) % rows
        tok = Int(tokidx[r])
        base = row * rowbytes
        sg = native_q8_row_dot(Val(T), Val(VN), gptrs[r], base, qw, qd, tok, cols, nd, tabs...) * scale
        su = native_q8_row_dot(Val(T), Val(VN), uptrs[r], base, qw, qd, tok, cols, nd, tabs...) * scale
        @inbounds act[idx] = (sg / (1.0f0 + exp(-sg))) * su
    end
    return act
end

function native_moe_down!(yroute::Vector{Float32}, dptrs, qw::Vector{UInt32},
                          qd::Vector{Float32}, rows::Int, cols::Int, rowbytes::Int,
                          nd::Int, scale::Float32, ::Val{T}, ::Val{VN}, tabs...) where {T,VN}
    m = length(dptrs)
    nout = m * rows
    Threads.@threads for idx in 1:nout
        r = (idx - 1) ÷ rows + 1
        row = (idx - 1) % rows
        base = row * rowbytes
        s = native_q8_row_dot(Val(T), Val(VN), dptrs[r], base, qw, qd, r - 1, cols, nd, tabs...) * scale
        @inbounds yroute[idx] = s
    end
    return yroute
end

# --- CPU backend (KA CPU) Q8 integer expert kernels ---
@inline function vdot8_packed(lo::UInt32, hi::UInt32, q0::UInt32, q1::UInt32)
    Base.llvmcall("""
        %va = bitcast i32 %0 to <4 x i8>
        %vb = bitcast i32 %1 to <4 x i8>
        %vc = bitcast i32 %2 to <4 x i8>
        %vd = bitcast i32 %3 to <4 x i8>
        %sa = sext <4 x i8> %va to <4 x i16>
        %sb = sext <4 x i8> %vb to <4 x i16>
        %sc = sext <4 x i8> %vc to <4 x i16>
        %sd = sext <4 x i8> %vd to <4 x i16>
        %pa = mul <4 x i16> %sa, %sc
        %pb = mul <4 x i16> %sb, %sd
        %p = add <4 x i16> %pa, %pb
        %x0 = extractelement <4 x i16> %p, i32 0
        %x1 = extractelement <4 x i16> %p, i32 1
        %x2 = extractelement <4 x i16> %p, i32 2
        %x3 = extractelement <4 x i16> %p, i32 3
        %s0 = sext i16 %x0 to i32
        %s1 = sext i16 %x1 to i32
        %s2 = sext i16 %x2 to i32
        %s3 = sext i16 %x3 to i32
        %r0 = add i32 %s0, %s1
        %r1 = add i32 %r0, %s2
        %r = add i32 %r1, %s3
        ret i32 %r
    """, Int32, Tuple{UInt32,UInt32,UInt32,UInt32}, lo, hi, q0, q1)
end

@inline function vdot16_packed(lo0::UInt32, hi0::UInt32, lo1::UInt32, hi1::UInt32,
                                q0::UInt32, q1::UInt32, q2::UInt32, q3::UInt32)
    Base.llvmcall("""
        %wlo = insertelement <2 x i32> undef, i32 %0, i32 0
        %wlo2 = insertelement <2 x i32> %wlo, i32 %2, i32 1
        %whi = insertelement <2 x i32> undef, i32 %1, i32 0
        %whi2 = insertelement <2 x i32> %whi, i32 %3, i32 1
        %wa16 = shufflevector <2 x i32> %wlo2, <2 x i32> %whi2, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
        %wa = bitcast <4 x i32> %wa16 to <16 x i8>
        %qlo = insertelement <2 x i32> undef, i32 %4, i32 0
        %qlo2 = insertelement <2 x i32> %qlo, i32 %6, i32 1
        %qhi = insertelement <2 x i32> undef, i32 %5, i32 0
        %qhi2 = insertelement <2 x i32> %qhi, i32 %7, i32 1
        %qa16 = shufflevector <2 x i32> %qlo2, <2 x i32> %qhi2, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
        %qa = bitcast <4 x i32> %qa16 to <16 x i8>
        %sa = sext <16 x i8> %wa to <16 x i16>
        %sb = sext <16 x i8> %qa to <16 x i16>
        %p = mul <16 x i16> %sa, %sb
        %p8 = bitcast <16 x i16> %p to <8 x i32>
        %sh = shl <8 x i32> %p8, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
        %even = ashr <8 x i32> %sh, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
        %odd = ashr <8 x i32> %p8, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>
        %sumv = add <8 x i32> %even, %odd
        %e0 = extractelement <8 x i32> %sumv, i32 0
        %e1 = extractelement <8 x i32> %sumv, i32 1
        %e2 = extractelement <8 x i32> %sumv, i32 2
        %e3 = extractelement <8 x i32> %sumv, i32 3
        %e4 = extractelement <8 x i32> %sumv, i32 4
        %e5 = extractelement <8 x i32> %sumv, i32 5
        %e6 = extractelement <8 x i32> %sumv, i32 6
        %e7 = extractelement <8 x i32> %sumv, i32 7
        %s01 = add i32 %e0, %e1
        %s23 = add i32 %e2, %e3
        %s45 = add i32 %e4, %e5
        %s67 = add i32 %e6, %e7
        %s03 = add i32 %s01, %s23
        %s47 = add i32 %s45, %s67
        %r = add i32 %s03, %s47
        ret i32 %r
    """, Int32, Tuple{UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,UInt32},
    lo0, hi0, lo1, hi1, q0, q1, q2, q3)
end

@inline function vsum16_packed(q0::UInt32, q1::UInt32, q2::UInt32, q3::UInt32)
    vsum8_packed(q0, q1) + vsum8_packed(q2, q3)
end

@inline function vsum8_packed(q0::UInt32, q1::UInt32)
    Base.llvmcall("""
        %va = bitcast i32 %0 to <4 x i8>
        %vb = bitcast i32 %1 to <4 x i8>
        %sa = sext <4 x i8> %va to <4 x i32>
        %sb = sext <4 x i8> %vb to <4 x i32>
        %p = add <4 x i32> %sa, %sb
        %x0 = extractelement <4 x i32> %p, i32 0
        %x1 = extractelement <4 x i32> %p, i32 1
        %x2 = extractelement <4 x i32> %p, i32 2
        %x3 = extractelement <4 x i32> %p, i32 3
        %r0 = add i32 %x0, %x1
        %r1 = add i32 %r0, %x2
        %r = add i32 %r1, %x3
        ret i32 %r
    """, Int32, Tuple{UInt32,UInt32}, q0, q1)
end

@kernel function cpu_quant_q8_rows_packed_kernel!(qw, qd, x, cols::Int, nt::Int)
    g = Int(@index(Global)) - 1
    nb = cols ÷ 32
    if g < nt * nb
        t = g ÷ nb
        b = g % nb
        base = t * cols + b * 32
        mx = 0.0f0
        @inbounds for j in 0:31
            mx = max(mx, abs(x[base + j + 1]))
        end
        d = mx / 127.0f0
        inv = mx > 0.0f0 ? 127.0f0 / mx : 0.0f0
        @inbounds qd[t * nb + b + 1] = d
        qbase = t * (cols ÷ 4) + b * 8
        w = UInt32(0)
        @inbounds for j in 0:31
            q = clamp(round(Int32, x[base + j + 1] * inv), Int32(-127), Int32(127))
            w |= UInt32(q & 0xff) << (8 * (j & 3))
            if (j & 3) == 3
                qw[qbase + (j >> 2) + 1] = w
                w = UInt32(0)
            end
        end
    end
    return
end

@inline function cpu_q8_row_dot(::Val{T}, ptr::Ptr{UInt8}, base::Int, qw, qd, tok::Int,
                                cols::Int, nd::Int, tabs...) where T
    acc = 0.0f0
    xbase = tok * (cols ÷ 4)
    dbase = tok * nd
    for s in 0:(cols ÷ 256 - 1)
        sbase = base + s * ((256 ÷ block_elems_launch(T)) * block_bytes_launch(T))
        for sub in 0:2:30
            lo0, hi0, d, m = qi_get(Val(T), ptr, sbase, sub, tabs...)
            lo1, hi1, d1, m1 = qi_get(Val(T), ptr, sbase, sub + 1, tabs...)
            woff = xbase + s * 64 + sub * 2
            q0 = qw[woff + 1]; q1 = qw[woff + 2]
            q2 = qw[woff + 3]; q3 = qw[woff + 4]
            dx = qd[dbase + s * 8 + (sub >> 2) + 1]
            dot = vdot16_packed(lo0, hi0, lo1, hi1, q0, q1, q2, q3)
            acc += d * dx * Float32(dot)
            if T == 12 || T == 13
                acc -= m * dx * Float32(vsum16_packed(q0, q1, q2, q3))
            end
        end
    end
    return acc
end

@inline function cpu_q8_row_dot_sb(::Val{T}, ptr::Ptr{UInt8}, base::Int, qw, qd, tok::Int,
                                        cols::Int, nd::Int, sb0::Int, sb1::Int, tabs...) where T
    acc = 0.0f0
    xbase = tok * (cols ÷ 4)
    dbase = tok * nd
    for s in sb0:(sb1 - 1)
        sbase = base + s * ((256 ÷ block_elems_launch(T)) * block_bytes_launch(T))
        for sub in 0:2:30
            lo0, hi0, d, m = qi_get(Val(T), ptr, sbase, sub, tabs...)
            lo1, hi1, d1, m1 = qi_get(Val(T), ptr, sbase, sub + 1, tabs...)
            woff = xbase + s * 64 + sub * 2
            q0 = qw[woff + 1]; q1 = qw[woff + 2]
            q2 = qw[woff + 3]; q3 = qw[woff + 4]
            dx = qd[dbase + s * 8 + (sub >> 2) + 1]
            dot = vdot16_packed(lo0, hi0, lo1, hi1, q0, q1, q2, q3)
            acc += d * dx * Float32(dot)
            if T == 12 || T == 13
                acc -= m * dx * Float32(vsum16_packed(q0, q1, q2, q3))
            end
        end
    end
    return acc
end

@kernel function cpu_q8_moe_gateup_split_kernel!(pg, pu, gptrs, uptrs, qw, qd, tokidx,
                                                 rows::Int, cols::Int, rowbytes::Int, nd::Int,
                                                 nchunks::Int, bpc::Int, ::Val{T},
                                                 iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                                 ksigns, kv4nl, tqlut) where T
    wi = Int(@index(Global)) - 1
    ch = wi % nchunks
    pair = wi ÷ nchunks
    r = pair ÷ rows
    row = pair % rows
    tok = Int(tokidx[r + 1])
    base = row * rowbytes
    sb0 = ch * bpc
    sb1 = min(sb0 + bpc, cols ÷ 256)
    sg = cpu_q8_row_dot_sb(Val(T), gptrs[r + 1], base, qw, qd, tok, cols, nd, sb0, sb1,
                           iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
    su = cpu_q8_row_dot_sb(Val(T), uptrs[r + 1], base, qw, qd, tok, cols, nd, sb0, sb1,
                           iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
    @inbounds pg[wi + 1] = sg
    @inbounds pu[wi + 1] = su
    return
end

@kernel function cpu_q8_moe_reduce_chunks_kernel!(act, pg, pu, nout::Int, nchunks::Int, scale::Float32)
    i = Int(@index(Global)) - 1
    i < nout || return
    sg = 0.0f0; su = 0.0f0
    @inbounds for c in 0:(nchunks - 1)
        o = i * nchunks + c + 1
        sg += pg[o]
        su += pu[o]
    end
    sg *= scale; su *= scale
    @inbounds act[i + 1] = (sg / (1.0f0 + exp(-sg))) * su
    return
end

# block geometry helpers matching the quant enum values used on CPU host side
@inline block_elems_launch(T::Int) = if T == 8 || T == 2 || T == 3 || T == 6 || T == 7 || T == 20 || T == 39
    32
elseif T == 41 || T == 42 || T == 142
    128
else
    256
end
@inline block_bytes_launch(T::Int) = if T == 8
    34
elseif T == 12 || T == 13 || T == 14
    T == 12 ? 144 : (T == 13 ? 176 : 210)
elseif T == 18
    98
elseif T == 21
    110
elseif T == 23
    136
elseif T == 16
    66
elseif T == 17
    74
elseif T == 22
    82
elseif T == 29
    56
elseif T == 2
    18
elseif T == 4 || T == 20
    18
else
    0
end

@kernel function cpu_q8_moe_gateup_kernel!(act, gptrs, uptrs, qw, qd, tokidx, rows::Int, cols::Int,
                                           rowbytes::Int, nd::Int, scale::Float32, ::Val{T},
                                           iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                           ksigns, kv4nl, tqlut) where T
    wi = Int(@index(Global)) - 1
    r = wi ÷ rows; row = wi % rows
    tok = Int(tokidx[r + 1])
    base = row * rowbytes
    sg = cpu_q8_row_dot(Val(T), gptrs[r + 1], base, qw, qd, tok, cols, nd,
                        iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) * scale
    su = cpu_q8_row_dot(Val(T), uptrs[r + 1], base, qw, qd, tok, cols, nd,
                        iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) * scale
    @inbounds act[wi + 1] = (sg / (1.0f0 + exp(-sg))) * su
    return
end

@kernel function cpu_q8_moe_down_split_kernel!(py, dptrs, qw, qd, rows::Int, cols::Int,
                                               rowbytes::Int, nd::Int, nchunks::Int, bpc::Int,
                                               ::Val{T}, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                               iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    wi = Int(@index(Global)) - 1
    ch = wi % nchunks
    pair = wi ÷ nchunks
    r = pair ÷ rows
    row = pair % rows
    base = row * rowbytes
    sb0 = ch * bpc
    sb1 = min(sb0 + bpc, cols ÷ 256)
    s = cpu_q8_row_dot_sb(Val(T), dptrs[r + 1], base, qw, qd, r, cols, nd, sb0, sb1,
                          iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
    @inbounds py[wi + 1] = s
    return
end

@kernel function cpu_q8_moe_down_reduce_kernel!(yroute, py, nout::Int, nchunks::Int, scale::Float32)
    i = Int(@index(Global)) - 1
    i < nout || return
    s = 0.0f0
    @inbounds for c in 0:(nchunks - 1)
        s += py[i * nchunks + c + 1]
    end
    @inbounds yroute[i + 1] = s * scale
    return
end

@kernel function cpu_q8_moe_down_kernel!(yroute, dptrs, qw, qd, rows::Int, cols::Int,
                                         rowbytes::Int, nd::Int, scale::Float32, ::Val{T},
                                         iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                         ksigns, kv4nl, tqlut) where T
    wi = Int(@index(Global)) - 1
    r = wi ÷ rows; row = wi % rows
    base = row * rowbytes
    s = cpu_q8_row_dot(Val(T), dptrs[r + 1], base, qw, qd, r, cols, nd,
                       iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) * scale
    @inbounds yroute[wi + 1] = s
    return
end

# --- Device-side MoE resident expert kernels (small decode/verify batches) ---
@inline function _warp_reduce_down(::Val{B}, v::Float32) where B
    for d in (16, 8, 4, 2, 1)
        v += device_shfl_down(Val(B), v, d)
    end
    return v
end

@kernel function moe_res_gateup_kernel!(og, ou, pool, table, ids, qs, qd, m::Int, k::Int,
                                        rows::Int, cols::Int, stride::Int,
                                        offg::Int, offu::Int, rbg::Int, rbu::Int,
                                        sbb::Int, scale::Float32, layer::Int, ne::Int,
                                        ::Val{T}, ::Val{B}, tabs...) where {T,B}
    gid = Int(@index(Global, Linear)) - 1
    tid = Int(@index(Local, Linear)) - 1
    block = gid ÷ 256
    warp = tid ÷ 32
    lane = tid & 31
    pair = block * 8 + warp
    total = m * rows
    ag = 0.0f0
    au = 0.0f0
    if pair < total
        r = pair ÷ rows
        row = pair % rows
        tok = r ÷ k
        e = Int(ids[r + 1])
        slot = (e >= 0 && e < ne) ? Int(table[layer * ne + e + 1]) : 0
        if slot > 0
            base = (slot - 1) * stride
            gbase = base + offg + row * rbg
            ubase = base + offu + row * rbu
            for sb in 0:(cols ÷ 256 - 1)
                lo, hi, d, mv = qi_get(Val(T), pool, gbase + sb * sbb, lane, tabs...)
                xo = tok * cols + sb * 256 + lane * 8
                xq0 = packed4_i8(qs, xo)
                xq1 = packed4_i8(qs, xo + 4)
                dx = qd[tok * (cols ÷ 32) + sb * 8 + (lane >> 2) + 1]
                ilo = reinterpret(Int32, lo); ihi = reinterpret(Int32, hi)
                dot = device_dp4a(Val(B), ilo, xq0, device_dp4a(Val(B), ihi, xq1, Int32(0)))
                inc = d * dx * Float32(dot)
                if q8_min_val(Val(T))
                    ones = Int32(0x01010101)
                    sx = device_dp4a(Val(B), ones, xq0, device_dp4a(Val(B), ones, xq1, Int32(0)))
                    inc -= mv * dx * Float32(sx)
                end
                ag += inc
                lo2, hi2, d2, mv2 = qi_get(Val(T), pool, ubase + sb * sbb, lane, tabs...)
                dot2 = device_dp4a(Val(B), reinterpret(Int32, lo2), xq0,
                                   device_dp4a(Val(B), reinterpret(Int32, hi2), xq1, Int32(0)))
                inc2 = d2 * dx * Float32(dot2)
                if q8_min_val(Val(T))
                    ones = Int32(0x01010101)
                    sx2 = device_dp4a(Val(B), ones, xq0, device_dp4a(Val(B), ones, xq1, Int32(0)))
                    inc2 -= mv2 * dx * Float32(sx2)
                end
                au += inc2
            end
        end
    end
    ag = _warp_reduce_down(Val(B), ag)
    au = _warp_reduce_down(Val(B), au)
    if pair < total && lane == 0
        @inbounds og[pair + 1] = ag * scale
        @inbounds ou[pair + 1] = au * scale
    end
    return
end

@kernel function moe_res_down_kernel!(yroute, pool, table, ids, qs, qd, m::Int, n::Int,
                                      rows::Int, stride::Int, offd::Int, rbd::Int, sbb::Int,
                                      scale::Float32, layer::Int, ne::Int,
                                      ::Val{T}, ::Val{B}, tabs...) where {T,B}
    gid = Int(@index(Global, Linear)) - 1
    tid = Int(@index(Local, Linear)) - 1
    block = gid ÷ 256
    warp = tid ÷ 32
    lane = tid & 31
    pair = block * 8 + warp
    total = m * n
    acc = 0.0f0
    if pair < total
        r = pair ÷ n
        row = pair % n
        e = Int(ids[r + 1])
        slot = (e >= 0 && e < ne) ? Int(table[layer * ne + e + 1]) : 0
        if slot > 0
            base = (slot - 1) * stride + offd + row * rbd
            for sb in 0:(rows ÷ 256 - 1)
                lo, hi, d, mv = qi_get(Val(T), pool, base + sb * sbb, lane, tabs...)
                xo = r * rows + sb * 256 + lane * 8
                xq0 = packed4_i8(qs, xo)
                xq1 = packed4_i8(qs, xo + 4)
                dx = qd[r * (rows ÷ 32) + sb * 8 + (lane >> 2) + 1]
                dot = device_dp4a(Val(B), reinterpret(Int32, lo), xq0,
                                  device_dp4a(Val(B), reinterpret(Int32, hi), xq1, Int32(0)))
                inc = d * dx * Float32(dot)
                if q8_min_val(Val(T))
                    ones = Int32(0x01010101)
                    sx = device_dp4a(Val(B), ones, xq0, device_dp4a(Val(B), ones, xq1, Int32(0)))
                    inc -= mv * dx * Float32(sx)
                end
                acc += inc
            end
        end
    end
    acc = _warp_reduce_down(Val(B), acc)
    if pair < total && lane == 0
        @inbounds yroute[pair + 1] = acc * scale
    end
    return
end

@kernel function moe_res_combine_kernel!(y, yroute, wts, T::Int, k::Int, n::Int)
    g = Int(@index(Global)) - 1
    if g < T * n
        t = g ÷ n
        row = g % n
        acc = 0.0f0
        for j in 0:(k - 1)
            r = t * k + j
            @inbounds acc += wts[r + 1] * yroute[r * n + row + 1]
        end
        @inbounds y[g + 1] += acc
    end
    return
end

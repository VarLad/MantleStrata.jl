# KernelAbstractions GPU kernels for Qwen4 inference on CUDA (through Mantle's device).
# All computation is single-token; prefill calls the step function per token.

import Mantle
import KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const, @localmem, @synchronize

# --- device dequantization ---
@inline function gpu_f16(lo::UInt8, hi::UInt8)
    reinterpret(Float16, UInt16(lo) | (UInt16(hi) << 8))
end
@inline function gpu_bf16(lo::UInt8, hi::UInt8)
    reinterpret(Float32, UInt32(UInt16(lo) | (UInt16(hi) << 8)) << 16)
end
@inline function gpu_f8(x::UInt8)
    ax = Int(x) & 0x7F
    (ax == 0 || ax == 0x7F) && return 0.0f0
    exp = ax >> 3; man = ax & 7
    mag = exp == 0 ? Float32(man) * (1.0f0 / 512.0f0) :
          reinterpret(Float32, UInt32((exp + 120) << 23 | (man << 20)))
    return (Int(x) & 0x80) != 0 ? -mag : mag
end
@inline function gpu_ue4m3(x::UInt8)
    (x == 0 || x == 0x7F) && return 0.0f0
    exp = (Int(x) >> 3) & 15; man = Int(x) & 7
    exp == 0 && return Float32(man) * (1.0f0 / 1024.0f0)
    return reinterpret(Float32, UInt32((exp + 119) << 23 | (man << 20)))
end
@inline function gpu_mxfp4_scale(e::UInt8)
    reinterpret(Float32, e < 2 ? UInt32(0x00200000) << UInt32(e) : UInt32(e - 1) << 23)
end
@inline function gpu_e8m0(e::UInt8)
    reinterpret(Float32, e == 0 ? UInt32(0x00400000) : UInt32(e) << 23)
end

@inline function gpu_tq1_trit(v::UInt8, n::Int)
    pow3 = (0x01, 0x03, 0x09, 0x1b, 0x51)
    w = (UInt32(v) * UInt32(pow3[n + 1])) & 0xff
    Float32((UInt32(w) * 3) >> 8) - 1.0f0
end

@inline function gpu_tq_state(src, qs0::Int, n::Int, t::Int)
    if n == 32
        s = (UInt32(src[qs0 + ((t + 31) & 31) + 1]) << 8) | UInt32(src[qs0 + t + 1])
    else
        off = (31 - t) * (n >> 2)
        bi = off >> 3
        w(i) = UInt32(src[qs0 + (i < n ? i : i - n) + 1])
        s = (UInt32(src[qs0 + bi + 1]) | (w(bi + 1) << 8) | (w(bi + 2) << 16)) >> (off & 7)
    end
    Int(s & 0x7fff)
end

@inline function gpu_scale_min_k4(j::Int, src, soff::Int)
    if j < 4
        (UInt8(src[soff + j + 1] & 0x3f), UInt8(src[soff + j + 4 + 1] & 0x3f))
    else
        (UInt8((src[soff + j + 4 + 1] & 0x0f) | ((src[soff + j - 4 + 1] >> 6) << 4)),
         UInt8((src[soff + j + 4 + 1] >> 4) | ((src[soff + j + 1] >> 6) << 4)))
    end
end

@inline function gpu_q3k_scales(src, bo::Int)
    aux = (UInt32(0), UInt32(0), UInt32(0), UInt32(0))
    for i in 0:2
        o = bo + 96 + 4 * i + 1
        a = UInt32(src[o]) | (UInt32(src[o+1]) << 8) | (UInt32(src[o+2]) << 16) | (UInt32(src[o+3]) << 24)
        aux = Base.setindex(aux, a, i + 1)
    end
    k1 = UInt32(0x03030303); k2 = UInt32(0x0f0f0f0f); tmp = aux[3]
    a1 = (aux[1] & k2) | ((tmp & k1) << 4)
    a2 = (aux[2] & k2) | (((tmp >> 2) & k1) << 4)
    a3 = ((aux[1] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
    a4 = ((aux[2] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
    (a1, a2, a3, a4)
end
@inline function gpu_q3k_scale(a::UInt32, idx::Int)
    b = UInt8((a >> (8 * (idx & 3))) & 0xff)
    Int8(reinterpret(Int8, b))
end

# GPU kernels and common CPU formats pass a compile-time constant. The CPU
# fallback passes an integer so an unfamiliar format never constructs a
# runtime Val type or needs a new method specialization for every format.
@inline block_format(::Val{T}) where T = T
@inline block_format(t::Int) = t

@inline function gpu_dequant_block!(out, outbase::Int, format::Union{Val,Int}, src, bo::Int, scale::Float32,
                                   iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
    T = block_format(format)
    @inline put(idx, v) = (out[outbase + idx + 1] = v * scale)
    at(i) = src[bo + i + 1]
    if T == 0 # F32, 32 values per thread
        @inbounds for j in 0:31
            o = bo + 4 * j + 1
            v = reinterpret(Float32, UInt32(src[o]) | (UInt32(src[o+1]) << 8) | (UInt32(src[o+2]) << 16) | (UInt32(src[o+3]) << 24))
            put(j, v)
        end
    elseif T == 1 # F16
        @inbounds for j in 0:31
            put(j, Float32(gpu_f16(at(2j), at(2j + 1))))
        end
    elseif T == 30 # BF16
        @inbounds for j in 0:31
            put(j, gpu_bf16(at(2j), at(2j + 1)))
        end
    elseif T == 43 # F8
        @inbounds for j in 0:31 put(j, gpu_f8(at(j))) end
    elseif T == 41 # Q1_0
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:127
            bit = (at(2 + (j >> 3)) >> (j & 7)) & 1
            put(j, d * Float32(2 * Int(bit) - 1))
        end
    elseif T == 42 || T == 142 # Q2_0/PQ2_0
        d = gpu_f16(at(0), at(1))
        nb = (T == 42 ? 18 : 34) - 2
        @inbounds for j in 0:(nb * 4 - 1)
            q = (at(2 + (j >> 2)) >> (2 * (j & 3))) & 3
            put(j, d * Float32(Int(q) - 1))
        end
    elseif T == 34 # TQ1_0
        d = gpu_f16(at(52), at(53))
        i = 0
        @inbounds for (base, width, count) in ((0, 32, 5), (32, 16, 5), (48, 4, 4))
            for trit in 0:(count - 1)
                for j in 0:(width - 1)
                    put(i, d * gpu_tq1_trit(at(base + j), trit)); i += 1
                end
            end
        end
    elseif T == 143 # PTQ1_0
        d = gpu_f16(at(26), at(27))
        o = 0
        @inbounds for n in 0:4, m in 0:15; put(o, d * gpu_tq1_trit(at(m), n)); o += 1; end
        @inbounds for n in 0:4, m in 0:7; put(o, d * gpu_tq1_trit(at(16 + m), n)); o += 1; end
        @inbounds for n in 0:3, j in 0:1; put(o, d * gpu_tq1_trit(at(24 + j), n)); o += 1; end
    elseif T == 35 # TQ2_0
        d = gpu_f16(at(64), at(65))
        @inbounds for j in 0:1
            for l in 0:3
                off = 32 * (j * 4 + l)
                for m in 0:31
                    c = (at(32 * j + m) >> (2 * l)) & 3
                    put(off + m, d * Float32(Int(c) - 1))
                end
            end
        end
    elseif T == 144 || T == 145 || T == 146 # TQ2_T/TQK6/TQK7
        d = gpu_f16(at(0), at(1))
        nqs = (T == 144 ? 32 : (T == 145 ? 24 : 28))
        @inbounds for t in 0:31
            s = gpu_tq_state(src, bo + 2, nqs, t)
            x = UInt32(s) * UInt32(0x9e3779b1)
            pa = Int((x >> 21) & 0x7ff) + 1
            pb = Int((x >> 10) & 0x7ff) + 1
            base = 4 * t
            put(base, d * tqlut[2 * pa - 1])
            put(base + 1, d * tqlut[2 * pa])
            put(base + 2, d * tqlut[2 * pb - 1])
            put(base + 3, d * tqlut[2 * pb])
        end
    elseif T == 2 || T == 3 || T == 6 || T == 7 # Q4_0/1 Q5_0/1
        high = (T == 6 || T == 7); offset = (T == 3 || T == 7)
        start = offset ? 4 : 2
        d = gpu_f16(at(0), at(1))
        offval = offset ? gpu_f16(at(2), at(3)) : 0.0f0
        qh = high ? (UInt32(at(start)) | (UInt32(at(start+1)) << 8) | (UInt32(at(start+2)) << 16) | (UInt32(at(start+3)) << 24)) : UInt32(0)
        qs = start + (high ? 4 : 0)
        zero = offset ? 0 : (high ? 16 : 8)
        @inbounds for j in 0:15
            q = at(qs + j)
            lo = Int(q & 0x0f) | (Int((qh >> j) & 1) * 16)
            hi = Int(q >> 4) | (Int((qh >> (j + 16)) & 1) * 16)
            put(j, d * Float32(lo - zero) + offval)
            put(j + 16, d * Float32(hi - zero) + offval)
        end
    elseif T == 8 || T == 9 # Q8_0 / Q8_1
        d = gpu_f16(at(0), at(1))
        start = T == 9 ? 4 : 2
        @inbounds for j in 0:31
            q = reinterpret(Int8, at(start + j))
            put(j, d * Float32(q))
        end
    elseif T == 15 # Q8K
        d = reinterpret(Float32, UInt32(at(0)) | (UInt32(at(1)) << 8) | (UInt32(at(2)) << 16) | (UInt32(at(3)) << 24))
        @inbounds for j in 0:255
            put(j, d * Float32(reinterpret(Int8, at(4 + j))))
        end
    elseif T == 10 # Q2K
        d = gpu_f16(at(80), at(81)); mn = gpu_f16(at(82), at(83))
        q = 16; is = 0; o = 0
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    s = at(is); is += 1
                    dl = d * Float32(s & 0x0f); ml = mn * Float32(s >> 4)
                    for l in 0:15
                        code = (at(q + l + 16 * half) >> shift) & 3
                        put(o, dl * Float32(code) - ml); o += 1
                    end
                end
            end
            q += 32
        end
    elseif T == 11 # Q3K
        d_all = gpu_f16(at(108), at(109))
        a1, a2, a3, a4 = gpu_q3k_scales(src, bo)
        scales = (a1, a2, a3, a4)
        q = 32; is = 0; o = 0; mask = 1
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    ai = is >> 2; sc = gpu_q3k_scale(scales[ai + 1], is)
                    dl = d_all * Float32(sc - Int8(32))
                    is += 1
                    for l in 0:15
                        i = l + 16 * half
                        v = Int((at(q + i) >> shift) & 3) - ((at(i) & mask) != 0 ? 0 : 4)
                        put(o, dl * Float32(v)); o += 1
                    end
                end
                mask <<= 1
            end
            q += 32
        end
    elseif T == 12 # Q4K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 16; o = 0
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            # Read each packed byte once. Direct, contiguous stores let LLVM
            # vectorize both halves without changing the order of rounding.
            for l in 1:32
                packed = src[bo + q + l]
                out[outbase + o + l] = (d1 * Float32(packed & 0x0f) - m1v) * scale
                out[outbase + o + 32 + l] = (d2 * Float32(packed >> 4) - m2v) * scale
            end
            q += 32; o += 64
        end
    elseif T == 13 # Q5K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 48; o = 0; u1 = UInt8(1); u2 = UInt8(2)
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                code = Int(at(q + l) & 0x0f) | ((at(16 + l) & u1) != 0 ? 16 : 0)
                put(o + l, d1 * Float32(code) - m1v)
                code2 = Int(at(q + l) >> 4) | ((at(16 + l) & u2) != 0 ? 16 : 0)
                put(o + 32 + l, d2 * Float32(code2) - m2v)
            end
            q += 32; o += 64; u1 <<= 2; u2 <<= 2
        end
    elseif T == 14 # Q6K
        d = gpu_f16(at(208), at(209))
        @inbounds for n in 0:1
            ql = 64 * n; qh = 128 + 32 * n; sc = 192 + 8 * n; yo = 128 * n
            for l in 0:31
                is = l >> 4
                q1 = (Int(at(ql + l) & 0x0f) | ((Int(at(qh + l)) & 3) << 4)) - 32
                q2 = (Int(at(ql + l + 32) & 0x0f) | (((Int(at(qh + l)) >> 2) & 3) << 4)) - 32
                q3 = (Int(at(ql + l) >> 4) | (((Int(at(qh + l)) >> 4) & 3) << 4)) - 32
                q4 = (Int(at(ql + l + 32) >> 4) | (((Int(at(qh + l)) >> 6) & 3) << 4)) - 32
                s0 = d * Float32(reinterpret(Int8, at(sc + is)))
                s1 = d * Float32(reinterpret(Int8, at(sc + is + 2)))
                s2 = d * Float32(reinterpret(Int8, at(sc + is + 4)))
                s3 = d * Float32(reinterpret(Int8, at(sc + is + 6)))
                put(yo + l, s0 * Float32(q1))
                put(yo + l + 32, s1 * Float32(q2))
                put(yo + l + 64, s2 * Float32(q3))
                put(yo + l + 96, s3 * Float32(q4))
            end
        end
    elseif T == 19 # IQ1S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qh = Int(at(34 + 2 * ib)) | (Int(at(35 + 2 * ib)) << 8)
            dl = d * Float32(2 * ((qh >> 12) & 7) + 1)
            delta = (qh & 0x8000) != 0 ? -1 : 1
            for l in 0:3
                gidx = Int(at(2 + 4 * ib + l)) | (((qh >> (3 * l)) & 7) << 8)
                grid = iq1s[gidx + 1]
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif T == 29 # IQ1M
        sc = (Int(at(48)) | (Int(at(49)) << 8), Int(at(50)) | (Int(at(51)) << 8),
              Int(at(52)) | (Int(at(53)) << 8), Int(at(54)) | (Int(at(55)) << 8))
        dbits = UInt16(((sc[1] >> 12) | ((sc[2] >> 8) & 0xf0) | ((sc[3] >> 4) & 0xf00) | (sc[4] & 0xf000)) & 0xffff)
        d = Float32(reinterpret(Float16, dbits))
        @inbounds for ib in 0:7
            for l in 0:3
                dl = d * Float32(2 * ((sc[(ib >> 1) + 1] >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1)
                qh = Int(at(32 + 2 * ib + (l >> 1))) >> (4 * (l & 1))
                gidx = Int(at(4 * ib + l)) | ((qh & 7) << 8)
                grid = iq1s[gidx + 1]
                delta = (qh & 8) != 0 ? -1 : 1
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif T == 16 # IQ2XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qs0 = 2 + 8 * ib
            aux = UInt32(at(qs0 + 4)) | (UInt32(at(qs0 + 5)) << 8) | (UInt32(at(qs0 + 6)) << 16) | (UInt32(at(qs0 + 7)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.25f0
            for l in 0:3
                grid = iq2xxsg[Int(at(qs0 + l)) + 1]
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sg))
                end
            end
        end
    elseif T == 17 # IQ2XS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(66 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(66 + ib) >> 4)) * 0.25f0
            for l in 0:3
                o = 2 + 2 * (4 * ib + l)
                q = Int(at(o)) | (Int(at(o + 1)) << 8)
                grid = iq2xsg[(q & 511) + 1]
                signs = Int(ksigns[((q >> 9) & 127) + 1])
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sg))
                end
            end
        end
    elseif T == 22 # IQ2S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(74 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(74 + ib) >> 4)) * 0.25f0
            for l in 0:3
                gidx = (Int(at(2 + 4 * ib + l)) | (((Int(at(66 + ib)) << (8 - 2 * l)) & 0x300))) & 1023
                grid = iq2sg[gidx + 1]
                sg = Int(at(34 + 4 * ib + l))
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (sg & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sgn))
                end
            end
        end
    elseif T == 18 # IQ3XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            aux = UInt32(at(66 + 4 * ib)) | (UInt32(at(66 + 4 * ib + 1)) << 8) | (UInt32(at(66 + 4 * ib + 2)) << 16) | (UInt32(at(66 + 4 * ib + 3)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
            for l in 0:3
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                g1 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l)) + 1]
                g2 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l + 1)) + 1]
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (signs & (1 << j)) != 0 ? -1 : 1
                    s2 = (signs & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    put(o + j, db * Float32(Int(v1) * s1))
                    put(o + j + 4, db * Float32(Int(v2) * s2))
                end
            end
        end
    elseif T == 21 # IQ3S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db = d * Float32(1 + 2 * ((Int(at(106 + (ib >> 1))) >> (4 * (ib & 1))) & 0x0f))
            for l in 0:3
                hb = Int(at(66 + ib))
                gidx1 = (Int(at(2 + 8 * ib + 2 * l)) | ((hb << (8 - 2 * l)) & 256)) & 511
                gidx2 = (Int(at(2 + 8 * ib + 2 * l + 1)) | ((hb << (7 - 2 * l)) & 256)) & 511
                g1 = iq3sg[gidx1 + 1]
                g2 = iq3sg[gidx2 + 1]
                sg = Int(at(74 + 4 * ib + l))
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (sg & (1 << j)) != 0 ? -1 : 1
                    s2 = (sg & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    put(o + j, db * Float32(Int(v1) * s1))
                    put(o + j + 4, db * Float32(Int(v2) * s2))
                end
            end
        end
    elseif T == 23 # IQ4XS
        d = gpu_f16(at(0), at(1))
        sh = Int(at(2)) | (Int(at(3)) << 8)
        @inbounds for ib in 0:7
            ls = Int((at(4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0f) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * Float32(ls - 32)
            for j in 0:15
                q = at(8 + 16 * ib + j)
                put(32 * ib + j, dl * Float32(kv4nl[Int(q & 0x0f) + 1]))
                put(32 * ib + j + 16, dl * Float32(kv4nl[Int(q >> 4) + 1]))
            end
        end
    elseif T == 20 # IQ4NL
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:15
            q = at(2 + j)
            put(j, d * Float32(kv4nl[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(kv4nl[Int(q >> 4) + 1]))
        end
    elseif T == 39 # MXFP4
        d = gpu_mxfp4_scale(at(0))
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for j in 0:15
            q = at(1 + j)
            put(j, d * Float32(kf[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(kf[Int(q >> 4) + 1]))
        end
    elseif T == 40 # NVFP4
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for s in 0:3
            d = gpu_ue4m3(at(s))
            for j in 0:7
                q = at(4 + 8 * s + j)
                put(16 * s + j, d * Float32(kf[Int(q & 0x0f) + 1]))
                put(16 * s + j + 8, d * Float32(kf[Int(q >> 4) + 1]))
            end
        end
    elseif T == 141 # MXFP8
        d = gpu_e8m0(at(0))
        @inbounds for j in 0:31
            q = at(1 + j)
            put(j, (q == 0x80 ? -0.0f0 : gpu_f8(q)) * d)
        end
    else
        # placeholder for unimplemented types; CPU fallback handles them
        @inbounds for j in 0:31
            out[outbase + j + 1] = 0.0f0
        end
    end
    return nothing
end


@inline function gpu_dequant_block_f16!(out, outbase::Int, ::Val{T}, src, bo::Int, scale::Float32,
                                   iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    @inline put(idx, v) = (out[outbase + idx + 1] = Float16(v * scale))
    at(i) = src[bo + i + 1]
    if T == 0 # F32, 32 values per thread
        @inbounds for j in 0:31
            o = bo + 4 * j + 1
            v = reinterpret(Float32, UInt32(src[o]) | (UInt32(src[o+1]) << 8) | (UInt32(src[o+2]) << 16) | (UInt32(src[o+3]) << 24))
            put(j, v)
        end
    elseif T == 1 # F16
        @inbounds for j in 0:31
            put(j, Float32(gpu_f16(at(2j), at(2j + 1))))
        end
    elseif T == 30 # BF16
        @inbounds for j in 0:31
            put(j, gpu_bf16(at(2j), at(2j + 1)))
        end
    elseif T == 43 # F8
        @inbounds for j in 0:31 put(j, gpu_f8(at(j))) end
    elseif T == 41 # Q1_0
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:127
            bit = (at(2 + (j >> 3)) >> (j & 7)) & 1
            put(j, d * Float32(2 * Int(bit) - 1))
        end
    elseif T == 42 || T == 142 # Q2_0/PQ2_0
        d = gpu_f16(at(0), at(1))
        nb = (T == 42 ? 18 : 34) - 2
        @inbounds for j in 0:(nb * 4 - 1)
            q = (at(2 + (j >> 2)) >> (2 * (j & 3))) & 3
            put(j, d * Float32(Int(q) - 1))
        end
    elseif T == 34 # TQ1_0
        d = gpu_f16(at(52), at(53))
        i = 0
        @inbounds for (base, width, count) in ((0, 32, 5), (32, 16, 5), (48, 4, 4))
            for trit in 0:(count - 1)
                for j in 0:(width - 1)
                    put(i, d * gpu_tq1_trit(at(base + j), trit)); i += 1
                end
            end
        end
    elseif T == 143 # PTQ1_0
        d = gpu_f16(at(26), at(27))
        o = 0
        @inbounds for n in 0:4, m in 0:15; put(o, d * gpu_tq1_trit(at(m), n)); o += 1; end
        @inbounds for n in 0:4, m in 0:7; put(o, d * gpu_tq1_trit(at(16 + m), n)); o += 1; end
        @inbounds for n in 0:3, j in 0:1; put(o, d * gpu_tq1_trit(at(24 + j), n)); o += 1; end
    elseif T == 35 # TQ2_0
        d = gpu_f16(at(64), at(65))
        @inbounds for j in 0:1
            for l in 0:3
                off = 32 * (j * 4 + l)
                for m in 0:31
                    c = (at(32 * j + m) >> (2 * l)) & 3
                    put(off + m, d * Float32(Int(c) - 1))
                end
            end
        end
    elseif T == 144 || T == 145 || T == 146 # TQ2_T/TQK6/TQK7
        d = gpu_f16(at(0), at(1))
        nqs = (T == 144 ? 32 : (T == 145 ? 24 : 28))
        @inbounds for t in 0:31
            s = gpu_tq_state(src, bo + 2, nqs, t)
            x = UInt32(s) * UInt32(0x9e3779b1)
            pa = Int((x >> 21) & 0x7ff) + 1
            pb = Int((x >> 10) & 0x7ff) + 1
            base = 4 * t
            put(base, d * tqlut[2 * pa - 1])
            put(base + 1, d * tqlut[2 * pa])
            put(base + 2, d * tqlut[2 * pb - 1])
            put(base + 3, d * tqlut[2 * pb])
        end
    elseif T == 2 || T == 3 || T == 6 || T == 7 # Q4_0/1 Q5_0/1
        high = (T == 6 || T == 7); offset = (T == 3 || T == 7)
        start = offset ? 4 : 2
        d = gpu_f16(at(0), at(1))
        offval = offset ? gpu_f16(at(2), at(3)) : 0.0f0
        qh = high ? (UInt32(at(start)) | (UInt32(at(start+1)) << 8) | (UInt32(at(start+2)) << 16) | (UInt32(at(start+3)) << 24)) : UInt32(0)
        qs = start + (high ? 4 : 0)
        zero = offset ? 0 : (high ? 16 : 8)
        @inbounds for j in 0:15
            q = at(qs + j)
            lo = Int(q & 0x0f) | (Int((qh >> j) & 1) * 16)
            hi = Int(q >> 4) | (Int((qh >> (j + 16)) & 1) * 16)
            put(j, d * Float32(lo - zero) + offval)
            put(j + 16, d * Float32(hi - zero) + offval)
        end
    elseif T == 8 || T == 9 # Q8_0 / Q8_1
        d = gpu_f16(at(0), at(1))
        start = T == 9 ? 4 : 2
        @inbounds for j in 0:31
            q = reinterpret(Int8, at(start + j))
            put(j, d * Float32(q))
        end
    elseif T == 15 # Q8K
        d = reinterpret(Float32, UInt32(at(0)) | (UInt32(at(1)) << 8) | (UInt32(at(2)) << 16) | (UInt32(at(3)) << 24))
        @inbounds for j in 0:255
            put(j, d * Float32(reinterpret(Int8, at(4 + j))))
        end
    elseif T == 10 # Q2K
        d = gpu_f16(at(80), at(81)); mn = gpu_f16(at(82), at(83))
        q = 16; is = 0; o = 0
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    s = at(is); is += 1
                    dl = d * Float32(s & 0x0f); ml = mn * Float32(s >> 4)
                    for l in 0:15
                        code = (at(q + l + 16 * half) >> shift) & 3
                        put(o, dl * Float32(code) - ml); o += 1
                    end
                end
            end
            q += 32
        end
    elseif T == 11 # Q3K
        d_all = gpu_f16(at(108), at(109))
        a1, a2, a3, a4 = gpu_q3k_scales(src, bo)
        scales = (a1, a2, a3, a4)
        q = 32; is = 0; o = 0; mask = 1
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    ai = is >> 2; sc = gpu_q3k_scale(scales[ai + 1], is)
                    dl = d_all * Float32(sc - Int8(32))
                    is += 1
                    for l in 0:15
                        i = l + 16 * half
                        v = Int((at(q + i) >> shift) & 3) - ((at(i) & mask) != 0 ? 0 : 4)
                        put(o, dl * Float32(v)); o += 1
                    end
                end
                mask <<= 1
            end
            q += 32
        end
    elseif T == 12 # Q4K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 16; o = 0
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                put(o + l, d1 * Float32(at(q + l) & 0x0f) - m1v)
                put(o + 32 + l, d2 * Float32(at(q + l) >> 4) - m2v)
            end
            q += 32; o += 64
        end
    elseif T == 13 # Q5K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 48; o = 0; u1 = UInt8(1); u2 = UInt8(2)
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                code = Int(at(q + l) & 0x0f) | ((at(16 + l) & u1) != 0 ? 16 : 0)
                put(o + l, d1 * Float32(code) - m1v)
                code2 = Int(at(q + l) >> 4) | ((at(16 + l) & u2) != 0 ? 16 : 0)
                put(o + 32 + l, d2 * Float32(code2) - m2v)
            end
            q += 32; o += 64; u1 <<= 2; u2 <<= 2
        end
    elseif T == 14 # Q6K
        d = gpu_f16(at(208), at(209))
        @inbounds for n in 0:1
            ql = 64 * n; qh = 128 + 32 * n; sc = 192 + 8 * n; yo = 128 * n
            for l in 0:31
                is = l >> 4
                q1 = (Int(at(ql + l) & 0x0f) | ((Int(at(qh + l)) & 3) << 4)) - 32
                q2 = (Int(at(ql + l + 32) & 0x0f) | (((Int(at(qh + l)) >> 2) & 3) << 4)) - 32
                q3 = (Int(at(ql + l) >> 4) | (((Int(at(qh + l)) >> 4) & 3) << 4)) - 32
                q4 = (Int(at(ql + l + 32) >> 4) | (((Int(at(qh + l)) >> 6) & 3) << 4)) - 32
                s0 = d * Float32(reinterpret(Int8, at(sc + is)))
                s1 = d * Float32(reinterpret(Int8, at(sc + is + 2)))
                s2 = d * Float32(reinterpret(Int8, at(sc + is + 4)))
                s3 = d * Float32(reinterpret(Int8, at(sc + is + 6)))
                put(yo + l, s0 * Float32(q1))
                put(yo + l + 32, s1 * Float32(q2))
                put(yo + l + 64, s2 * Float32(q3))
                put(yo + l + 96, s3 * Float32(q4))
            end
        end
    elseif T == 19 # IQ1S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qh = Int(at(34 + 2 * ib)) | (Int(at(35 + 2 * ib)) << 8)
            dl = d * Float32(2 * ((qh >> 12) & 7) + 1)
            delta = (qh & 0x8000) != 0 ? -1 : 1
            for l in 0:3
                gidx = Int(at(2 + 4 * ib + l)) | (((qh >> (3 * l)) & 7) << 8)
                grid = iq1s[gidx + 1]
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif T == 29 # IQ1M
        sc = (Int(at(48)) | (Int(at(49)) << 8), Int(at(50)) | (Int(at(51)) << 8),
              Int(at(52)) | (Int(at(53)) << 8), Int(at(54)) | (Int(at(55)) << 8))
        dbits = UInt16(((sc[1] >> 12) | ((sc[2] >> 8) & 0xf0) | ((sc[3] >> 4) & 0xf00) | (sc[4] & 0xf000)) & 0xffff)
        d = Float32(reinterpret(Float16, dbits))
        @inbounds for ib in 0:7
            for l in 0:3
                dl = d * Float32(2 * ((sc[(ib >> 1) + 1] >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1)
                qh = Int(at(32 + 2 * ib + (l >> 1))) >> (4 * (l & 1))
                gidx = Int(at(4 * ib + l)) | ((qh & 7) << 8)
                grid = iq1s[gidx + 1]
                delta = (qh & 8) != 0 ? -1 : 1
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif T == 16 # IQ2XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qs0 = 2 + 8 * ib
            aux = UInt32(at(qs0 + 4)) | (UInt32(at(qs0 + 5)) << 8) | (UInt32(at(qs0 + 6)) << 16) | (UInt32(at(qs0 + 7)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.25f0
            for l in 0:3
                grid = iq2xxsg[Int(at(qs0 + l)) + 1]
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sg))
                end
            end
        end
    elseif T == 17 # IQ2XS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(66 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(66 + ib) >> 4)) * 0.25f0
            for l in 0:3
                o = 2 + 2 * (4 * ib + l)
                q = Int(at(o)) | (Int(at(o + 1)) << 8)
                grid = iq2xsg[(q & 511) + 1]
                signs = Int(ksigns[((q >> 9) & 127) + 1])
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sg))
                end
            end
        end
    elseif T == 22 # IQ2S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(74 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(74 + ib) >> 4)) * 0.25f0
            for l in 0:3
                gidx = (Int(at(2 + 4 * ib + l)) | (((Int(at(66 + ib)) << (8 - 2 * l)) & 0x300))) & 1023
                grid = iq2sg[gidx + 1]
                sg = Int(at(34 + 4 * ib + l))
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (sg & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sgn))
                end
            end
        end
    elseif T == 18 # IQ3XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            aux = UInt32(at(66 + 4 * ib)) | (UInt32(at(66 + 4 * ib + 1)) << 8) | (UInt32(at(66 + 4 * ib + 2)) << 16) | (UInt32(at(66 + 4 * ib + 3)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
            for l in 0:3
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                g1 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l)) + 1]
                g2 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l + 1)) + 1]
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (signs & (1 << j)) != 0 ? -1 : 1
                    s2 = (signs & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    put(o + j, db * Float32(Int(v1) * s1))
                    put(o + j + 4, db * Float32(Int(v2) * s2))
                end
            end
        end
    elseif T == 21 # IQ3S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db = d * Float32(1 + 2 * ((Int(at(106 + (ib >> 1))) >> (4 * (ib & 1))) & 0x0f))
            for l in 0:3
                hb = Int(at(66 + ib))
                gidx1 = (Int(at(2 + 8 * ib + 2 * l)) | ((hb << (8 - 2 * l)) & 256)) & 511
                gidx2 = (Int(at(2 + 8 * ib + 2 * l + 1)) | ((hb << (7 - 2 * l)) & 256)) & 511
                g1 = iq3sg[gidx1 + 1]
                g2 = iq3sg[gidx2 + 1]
                sg = Int(at(74 + 4 * ib + l))
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (sg & (1 << j)) != 0 ? -1 : 1
                    s2 = (sg & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    put(o + j, db * Float32(Int(v1) * s1))
                    put(o + j + 4, db * Float32(Int(v2) * s2))
                end
            end
        end
    elseif T == 23 # IQ4XS
        d = gpu_f16(at(0), at(1))
        sh = Int(at(2)) | (Int(at(3)) << 8)
        @inbounds for ib in 0:7
            ls = Int((at(4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0f) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * Float32(ls - 32)
            for j in 0:15
                q = at(8 + 16 * ib + j)
                put(32 * ib + j, dl * Float32(kv4nl[Int(q & 0x0f) + 1]))
                put(32 * ib + j + 16, dl * Float32(kv4nl[Int(q >> 4) + 1]))
            end
        end
    elseif T == 20 # IQ4NL
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:15
            q = at(2 + j)
            put(j, d * Float32(kv4nl[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(kv4nl[Int(q >> 4) + 1]))
        end
    elseif T == 39 # MXFP4
        d = gpu_mxfp4_scale(at(0))
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for j in 0:15
            q = at(1 + j)
            put(j, d * Float32(kf[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(kf[Int(q >> 4) + 1]))
        end
    elseif T == 40 # NVFP4
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for s in 0:3
            d = gpu_ue4m3(at(s))
            for j in 0:7
                q = at(4 + 8 * s + j)
                put(16 * s + j, d * Float32(kf[Int(q & 0x0f) + 1]))
                put(16 * s + j + 8, d * Float32(kf[Int(q >> 4) + 1]))
            end
        end
    elseif T == 141 # MXFP8
        d = gpu_e8m0(at(0))
        @inbounds for j in 0:31
            q = at(1 + j)
            put(j, (q == 0x80 ? -0.0f0 : gpu_f8(q)) * d)
        end
    else
        # placeholder for unimplemented types; CPU fallback handles them
        @inbounds for j in 0:31
            out[outbase + j + 1] = 0.0f0
        end
    end
    return nothing
end


@inline function gpu_dequant_block_dot(src, bo::Int, scale::Float32, x, xoff::Int,
                                        ::Val{T}, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                        iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    acc = 0.0f0

    at(i) = src[bo + i + 1]
    if T == 0 # F32, 32 values per thread
        @inbounds for j in 0:31
            o = bo + 4 * j + 1
            v = reinterpret(Float32, UInt32(src[o]) | (UInt32(src[o+1]) << 8) | (UInt32(src[o+2]) << 16) | (UInt32(src[o+3]) << 24))
            (acc += (v) * x[xoff + (j) + 1])
        end
    elseif T == 1 # F16
        @inbounds for j in 0:31
            (acc += (Float32(gpu_f16(at(2j), at(2j + 1)))) * x[xoff + (j) + 1])
        end
    elseif T == 30 # BF16
        @inbounds for j in 0:31
            (acc += (gpu_bf16(at(2j), at(2j + 1))) * x[xoff + (j) + 1])
        end
    elseif T == 43 # F8
        @inbounds for j in 0:31 (acc += (gpu_f8(at(j))) * x[xoff + (j) + 1]) end
    elseif T == 41 # Q1_0
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:127
            bit = (at(2 + (j >> 3)) >> (j & 7)) & 1
            (acc += (d * Float32(2 * Int(bit) - 1)) * x[xoff + (j) + 1])
        end
    elseif T == 42 || T == 142 # Q2_0/PQ2_0
        d = gpu_f16(at(0), at(1))
        nb = (T == 42 ? 18 : 34) - 2
        @inbounds for j in 0:(nb * 4 - 1)
            q = (at(2 + (j >> 2)) >> (2 * (j & 3))) & 3
            (acc += (d * Float32(Int(q) - 1)) * x[xoff + (j) + 1])
        end
    elseif T == 34 # TQ1_0
        d = gpu_f16(at(52), at(53))
        i = 0
        @inbounds for (base, width, count) in ((0, 32, 5), (32, 16, 5), (48, 4, 4))
            for trit in 0:(count - 1)
                for j in 0:(width - 1)
                    (acc += (d * gpu_tq1_trit(at(base + j), trit)) * x[xoff + (i) + 1]); i += 1
                end
            end
        end
    elseif T == 143 # PTQ1_0
        d = gpu_f16(at(26), at(27))
        o = 0
        @inbounds for n in 0:4, m in 0:15; (acc += (d * gpu_tq1_trit(at(m), n)) * x[xoff + (o) + 1]); o += 1; end
        @inbounds for n in 0:4, m in 0:7; (acc += (d * gpu_tq1_trit(at(16 + m), n)) * x[xoff + (o) + 1]); o += 1; end
        @inbounds for n in 0:3, j in 0:1; (acc += (d * gpu_tq1_trit(at(24 + j), n)) * x[xoff + (o) + 1]); o += 1; end
    elseif T == 35 # TQ2_0
        d = gpu_f16(at(64), at(65))
        @inbounds for j in 0:1
            for l in 0:3
                off = 32 * (j * 4 + l)
                for m in 0:31
                    c = (at(32 * j + m) >> (2 * l)) & 3
                    (acc += (d * Float32(Int(c) - 1)) * x[xoff + (off + m) + 1])
                end
            end
        end
    elseif T == 144 || T == 145 || T == 146 # TQ2_T/TQK6/TQK7
        d = gpu_f16(at(0), at(1))
        nqs = (T == 144 ? 32 : (T == 145 ? 24 : 28))
        @inbounds for t in 0:31
            s = gpu_tq_state(src, bo + 2, nqs, t)
            x = UInt32(s) * UInt32(0x9e3779b1)
            pa = Int((x >> 21) & 0x7ff) + 1
            pb = Int((x >> 10) & 0x7ff) + 1
            base = 4 * t
            (acc += (d * tqlut[2 * pa - 1]) * x[xoff + (base) + 1])
            (acc += (d * tqlut[2 * pa]) * x[xoff + (base + 1) + 1])
            (acc += (d * tqlut[2 * pb - 1]) * x[xoff + (base + 2) + 1])
            (acc += (d * tqlut[2 * pb]) * x[xoff + (base + 3) + 1])
        end
    elseif T == 2 || T == 3 || T == 6 || T == 7 # Q4_0/1 Q5_0/1
        high = (T == 6 || T == 7); offset = (T == 3 || T == 7)
        start = offset ? 4 : 2
        d = gpu_f16(at(0), at(1))
        offval = offset ? gpu_f16(at(2), at(3)) : 0.0f0
        qh = high ? (UInt32(at(start)) | (UInt32(at(start+1)) << 8) | (UInt32(at(start+2)) << 16) | (UInt32(at(start+3)) << 24)) : UInt32(0)
        qs = start + (high ? 4 : 0)
        zero = offset ? 0 : (high ? 16 : 8)
        @inbounds for j in 0:15
            q = at(qs + j)
            lo = Int(q & 0x0f) | (Int((qh >> j) & 1) * 16)
            hi = Int(q >> 4) | (Int((qh >> (j + 16)) & 1) * 16)
            (acc += (d * Float32(lo - zero) + offval) * x[xoff + (j) + 1])
            (acc += (d * Float32(hi - zero) + offval) * x[xoff + (j + 16) + 1])
        end
    elseif T == 8 || T == 9 # Q8_0 / Q8_1
        d = gpu_f16(at(0), at(1))
        start = T == 9 ? 4 : 2
        @inbounds for j in 0:31
            q = reinterpret(Int8, at(start + j))
            (acc += (d * Float32(q)) * x[xoff + (j) + 1])
        end
    elseif T == 15 # Q8K
        d = reinterpret(Float32, UInt32(at(0)) | (UInt32(at(1)) << 8) | (UInt32(at(2)) << 16) | (UInt32(at(3)) << 24))
        @inbounds for j in 0:255
            (acc += (d * Float32(reinterpret(Int8, at(4 + j)))) * x[xoff + (j) + 1])
        end
    elseif T == 10 # Q2K
        d = gpu_f16(at(80), at(81)); mn = gpu_f16(at(82), at(83))
        q = 16; is = 0; o = 0
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    s = at(is); is += 1
                    dl = d * Float32(s & 0x0f); ml = mn * Float32(s >> 4)
                    for l in 0:15
                        code = (at(q + l + 16 * half) >> shift) & 3
                        (acc += (dl * Float32(code) - ml) * x[xoff + (o) + 1]); o += 1
                    end
                end
            end
            q += 32
        end
    elseif T == 11 # Q3K
        d_all = gpu_f16(at(108), at(109))
        a1, a2, a3, a4 = gpu_q3k_scales(src, bo)
        scales = (a1, a2, a3, a4)
        q = 32; is = 0; o = 0; mask = 1
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    ai = is >> 2; sc = gpu_q3k_scale(scales[ai + 1], is)
                    dl = d_all * Float32(sc - Int8(32))
                    is += 1
                    for l in 0:15
                        i = l + 16 * half
                        v = Int((at(q + i) >> shift) & 3) - ((at(i) & mask) != 0 ? 0 : 4)
                        (acc += (dl * Float32(v)) * x[xoff + (o) + 1]); o += 1
                    end
                end
                mask <<= 1
            end
            q += 32
        end
    elseif T == 12 # Q4K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 16; o = 0
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                (acc += (d1 * Float32(at(q + l) & 0x0f) - m1v) * x[xoff + (o + l) + 1])
                (acc += (d2 * Float32(at(q + l) >> 4) - m2v) * x[xoff + (o + 32 + l) + 1])
            end
            q += 32; o += 64
        end
    elseif T == 13 # Q5K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 48; o = 0; u1 = UInt8(1); u2 = UInt8(2)
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                code = Int(at(q + l) & 0x0f) | ((at(16 + l) & u1) != 0 ? 16 : 0)
                (acc += (d1 * Float32(code) - m1v) * x[xoff + (o + l) + 1])
                code2 = Int(at(q + l) >> 4) | ((at(16 + l) & u2) != 0 ? 16 : 0)
                (acc += (d2 * Float32(code2) - m2v) * x[xoff + (o + 32 + l) + 1])
            end
            q += 32; o += 64; u1 <<= 2; u2 <<= 2
        end
    elseif T == 14 # Q6K
        d = gpu_f16(at(208), at(209))
        @inbounds for n in 0:1
            ql = 64 * n; qh = 128 + 32 * n; sc = 192 + 8 * n; yo = 128 * n
            for l in 0:31
                is = l >> 4
                q1 = (Int(at(ql + l) & 0x0f) | ((Int(at(qh + l)) & 3) << 4)) - 32
                q2 = (Int(at(ql + l + 32) & 0x0f) | (((Int(at(qh + l)) >> 2) & 3) << 4)) - 32
                q3 = (Int(at(ql + l) >> 4) | (((Int(at(qh + l)) >> 4) & 3) << 4)) - 32
                q4 = (Int(at(ql + l + 32) >> 4) | (((Int(at(qh + l)) >> 6) & 3) << 4)) - 32
                s0 = d * Float32(reinterpret(Int8, at(sc + is)))
                s1 = d * Float32(reinterpret(Int8, at(sc + is + 2)))
                s2 = d * Float32(reinterpret(Int8, at(sc + is + 4)))
                s3 = d * Float32(reinterpret(Int8, at(sc + is + 6)))
                (acc += (s0 * Float32(q1)) * x[xoff + (yo + l) + 1])
                (acc += (s1 * Float32(q2)) * x[xoff + (yo + l + 32) + 1])
                (acc += (s2 * Float32(q3)) * x[xoff + (yo + l + 64) + 1])
                (acc += (s3 * Float32(q4)) * x[xoff + (yo + l + 96) + 1])
            end
        end
    elseif T == 19 # IQ1S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qh = Int(at(34 + 2 * ib)) | (Int(at(35 + 2 * ib)) << 8)
            dl = d * Float32(2 * ((qh >> 12) & 7) + 1)
            delta = (qh & 0x8000) != 0 ? -1 : 1
            for l in 0:3
                gidx = Int(at(2 + 4 * ib + l)) | (((qh >> (3 * l)) & 7) << 8)
                grid = iq1s[gidx + 1]
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    (acc += (dl * 0.125f0 * Float32(8 * Int(g) + delta)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 29 # IQ1M
        sc = (Int(at(48)) | (Int(at(49)) << 8), Int(at(50)) | (Int(at(51)) << 8),
              Int(at(52)) | (Int(at(53)) << 8), Int(at(54)) | (Int(at(55)) << 8))
        dbits = UInt16(((sc[1] >> 12) | ((sc[2] >> 8) & 0xf0) | ((sc[3] >> 4) & 0xf00) | (sc[4] & 0xf000)) & 0xffff)
        d = Float32(reinterpret(Float16, dbits))
        @inbounds for ib in 0:7
            for l in 0:3
                dl = d * Float32(2 * ((sc[(ib >> 1) + 1] >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1)
                qh = Int(at(32 + 2 * ib + (l >> 1))) >> (4 * (l & 1))
                gidx = Int(at(4 * ib + l)) | ((qh & 7) << 8)
                grid = iq1s[gidx + 1]
                delta = (qh & 8) != 0 ? -1 : 1
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    (acc += (dl * 0.125f0 * Float32(8 * Int(g) + delta)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 16 # IQ2XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qs0 = 2 + 8 * ib
            aux = UInt32(at(qs0 + 4)) | (UInt32(at(qs0 + 5)) << 8) | (UInt32(at(qs0 + 6)) << 16) | (UInt32(at(qs0 + 7)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.25f0
            for l in 0:3
                grid = iq2xxsg[Int(at(qs0 + l)) + 1]
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    (acc += (db * Float32(Int(gv) * sg)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 17 # IQ2XS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(66 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(66 + ib) >> 4)) * 0.25f0
            for l in 0:3
                o = 2 + 2 * (4 * ib + l)
                q = Int(at(o)) | (Int(at(o + 1)) << 8)
                grid = iq2xsg[(q & 511) + 1]
                signs = Int(ksigns[((q >> 9) & 127) + 1])
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    (acc += (db * Float32(Int(gv) * sg)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 22 # IQ2S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(74 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(74 + ib) >> 4)) * 0.25f0
            for l in 0:3
                gidx = (Int(at(2 + 4 * ib + l)) | (((Int(at(66 + ib)) << (8 - 2 * l)) & 0x300))) & 1023
                grid = iq2sg[gidx + 1]
                sg = Int(at(34 + 4 * ib + l))
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (sg & (1 << j)) != 0 ? -1 : 1
                    (acc += (db * Float32(Int(gv) * sgn)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 18 # IQ3XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            aux = UInt32(at(66 + 4 * ib)) | (UInt32(at(66 + 4 * ib + 1)) << 8) | (UInt32(at(66 + 4 * ib + 2)) << 16) | (UInt32(at(66 + 4 * ib + 3)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
            for l in 0:3
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                g1 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l)) + 1]
                g2 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l + 1)) + 1]
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (signs & (1 << j)) != 0 ? -1 : 1
                    s2 = (signs & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    (acc += (db * Float32(Int(v1) * s1)) * x[xoff + (o + j) + 1])
                    (acc += (db * Float32(Int(v2) * s2)) * x[xoff + (o + j + 4) + 1])
                end
            end
        end
    elseif T == 21 # IQ3S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db = d * Float32(1 + 2 * ((Int(at(106 + (ib >> 1))) >> (4 * (ib & 1))) & 0x0f))
            for l in 0:3
                hb = Int(at(66 + ib))
                gidx1 = (Int(at(2 + 8 * ib + 2 * l)) | ((hb << (8 - 2 * l)) & 256)) & 511
                gidx2 = (Int(at(2 + 8 * ib + 2 * l + 1)) | ((hb << (7 - 2 * l)) & 256)) & 511
                g1 = iq3sg[gidx1 + 1]
                g2 = iq3sg[gidx2 + 1]
                sg = Int(at(74 + 4 * ib + l))
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (sg & (1 << j)) != 0 ? -1 : 1
                    s2 = (sg & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    (acc += (db * Float32(Int(v1) * s1)) * x[xoff + (o + j) + 1])
                    (acc += (db * Float32(Int(v2) * s2)) * x[xoff + (o + j + 4) + 1])
                end
            end
        end
    elseif T == 23 # IQ4XS
        d = gpu_f16(at(0), at(1))
        sh = Int(at(2)) | (Int(at(3)) << 8)
        @inbounds for ib in 0:7
            ls = Int((at(4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0f) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * Float32(ls - 32)
            for j in 0:15
                q = at(8 + 16 * ib + j)
                (acc += (dl * Float32(kv4nl[Int(q & 0x0f) + 1])) * x[xoff + (32 * ib + j) + 1])
                (acc += (dl * Float32(kv4nl[Int(q >> 4) + 1])) * x[xoff + (32 * ib + j + 16) + 1])
            end
        end
    elseif T == 20 # IQ4NL
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:15
            q = at(2 + j)
            (acc += (d * Float32(kv4nl[Int(q & 0x0f) + 1])) * x[xoff + (j) + 1])
            (acc += (d * Float32(kv4nl[Int(q >> 4) + 1])) * x[xoff + (j + 16) + 1])
        end
    elseif T == 39 # MXFP4
        d = gpu_mxfp4_scale(at(0))
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for j in 0:15
            q = at(1 + j)
            (acc += (d * Float32(kf[Int(q & 0x0f) + 1])) * x[xoff + (j) + 1])
            (acc += (d * Float32(kf[Int(q >> 4) + 1])) * x[xoff + (j + 16) + 1])
        end
    elseif T == 40 # NVFP4
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for s in 0:3
            d = gpu_ue4m3(at(s))
            for j in 0:7
                q = at(4 + 8 * s + j)
                (acc += (d * Float32(kf[Int(q & 0x0f) + 1])) * x[xoff + (16 * s + j) + 1])
                (acc += (d * Float32(kf[Int(q >> 4) + 1])) * x[xoff + (16 * s + j + 8) + 1])
            end
        end
    elseif T == 141 # MXFP8
        d = gpu_e8m0(at(0))
        @inbounds for j in 0:31
            q = at(1 + j)
            (acc += ((q == 0x80 ? -0.0f0 : gpu_f8(q)) * d) * x[xoff + (j) + 1])
        end
    else
        # unsupported type: zero contribution
    end
    return acc * scale
end

@inline function gpu_dequant_block_ptr!(out, outbase::Int, ::Val{T}, ptr::Ptr{UInt8}, bo::Int, scale::Float32,
                                   iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    @inline put(idx, v) = (out[outbase + idx + 1] = v * scale)
    getb(i) = unsafe_load(ptr + i - 1)
    at(i) = getb(bo + i + 1)
    if T == 0 # F32, 32 values per thread
        @inbounds for j in 0:31
            o = bo + 4 * j + 1
            v = reinterpret(Float32, UInt32(getb(o)) | (UInt32(getb(o+1)) << 8) | (UInt32(getb(o+2)) << 16) | (UInt32(getb(o+3)) << 24))
            put(j, v)
        end
    elseif T == 1 # F16
        @inbounds for j in 0:31
            put(j, Float32(gpu_f16(at(2j), at(2j + 1))))
        end
    elseif T == 30 # BF16
        @inbounds for j in 0:31
            put(j, gpu_bf16(at(2j), at(2j + 1)))
        end
    elseif T == 43 # F8
        @inbounds for j in 0:31 put(j, gpu_f8(at(j))) end
    elseif T == 41 # Q1_0
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:127
            bit = (at(2 + (j >> 3)) >> (j & 7)) & 1
            put(j, d * Float32(2 * Int(bit) - 1))
        end
    elseif T == 42 || T == 142 # Q2_0/PQ2_0
        d = gpu_f16(at(0), at(1))
        nb = (T == 42 ? 18 : 34) - 2
        @inbounds for j in 0:(nb * 4 - 1)
            q = (at(2 + (j >> 2)) >> (2 * (j & 3))) & 3
            put(j, d * Float32(Int(q) - 1))
        end
    elseif T == 34 # TQ1_0
        d = gpu_f16(at(52), at(53))
        i = 0
        @inbounds for (base, width, count) in ((0, 32, 5), (32, 16, 5), (48, 4, 4))
            for trit in 0:(count - 1)
                for j in 0:(width - 1)
                    put(i, d * gpu_tq1_trit(at(base + j), trit)); i += 1
                end
            end
        end
    elseif T == 143 # PTQ1_0
        d = gpu_f16(at(26), at(27))
        o = 0
        @inbounds for n in 0:4, m in 0:15; put(o, d * gpu_tq1_trit(at(m), n)); o += 1; end
        @inbounds for n in 0:4, m in 0:7; put(o, d * gpu_tq1_trit(at(16 + m), n)); o += 1; end
        @inbounds for n in 0:3, j in 0:1; put(o, d * gpu_tq1_trit(at(24 + j), n)); o += 1; end
    elseif T == 35 # TQ2_0
        d = gpu_f16(at(64), at(65))
        @inbounds for j in 0:1
            for l in 0:3
                off = 32 * (j * 4 + l)
                for m in 0:31
                    c = (at(32 * j + m) >> (2 * l)) & 3
                    put(off + m, d * Float32(Int(c) - 1))
                end
            end
        end
    elseif T == 144 || T == 145 || T == 146 # TQ2_T/TQK6/TQK7
        d = gpu_f16(at(0), at(1))
        nqs = (T == 144 ? 32 : (T == 145 ? 24 : 28))
        @inbounds for t in 0:31
            s = gpu_tq_state(src, bo + 2, nqs, t)
            x = UInt32(s) * UInt32(0x9e3779b1)
            pa = Int((x >> 21) & 0x7ff) + 1
            pb = Int((x >> 10) & 0x7ff) + 1
            base = 4 * t
            put(base, d * tqlut[2 * pa - 1])
            put(base + 1, d * tqlut[2 * pa])
            put(base + 2, d * tqlut[2 * pb - 1])
            put(base + 3, d * tqlut[2 * pb])
        end
    elseif T == 2 || T == 3 || T == 6 || T == 7 # Q4_0/1 Q5_0/1
        high = (T == 6 || T == 7); offset = (T == 3 || T == 7)
        start = offset ? 4 : 2
        d = gpu_f16(at(0), at(1))
        offval = offset ? gpu_f16(at(2), at(3)) : 0.0f0
        qh = high ? (UInt32(at(start)) | (UInt32(at(start+1)) << 8) | (UInt32(at(start+2)) << 16) | (UInt32(at(start+3)) << 24)) : UInt32(0)
        qs = start + (high ? 4 : 0)
        zero = offset ? 0 : (high ? 16 : 8)
        @inbounds for j in 0:15
            q = at(qs + j)
            lo = Int(q & 0x0f) | (Int((qh >> j) & 1) * 16)
            hi = Int(q >> 4) | (Int((qh >> (j + 16)) & 1) * 16)
            put(j, d * Float32(lo - zero) + offval)
            put(j + 16, d * Float32(hi - zero) + offval)
        end
    elseif T == 8 || T == 9 # Q8_0 / Q8_1
        d = gpu_f16(at(0), at(1))
        start = T == 9 ? 4 : 2
        @inbounds for j in 0:31
            q = reinterpret(Int8, at(start + j))
            put(j, d * Float32(q))
        end
    elseif T == 15 # Q8K
        d = reinterpret(Float32, UInt32(at(0)) | (UInt32(at(1)) << 8) | (UInt32(at(2)) << 16) | (UInt32(at(3)) << 24))
        @inbounds for j in 0:255
            put(j, d * Float32(reinterpret(Int8, at(4 + j))))
        end
    elseif T == 10 # Q2K
        d = gpu_f16(at(80), at(81)); mn = gpu_f16(at(82), at(83))
        q = 16; is = 0; o = 0
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    s = at(is); is += 1
                    dl = d * Float32(s & 0x0f); ml = mn * Float32(s >> 4)
                    for l in 0:15
                        code = (at(q + l + 16 * half) >> shift) & 3
                        put(o, dl * Float32(code) - ml); o += 1
                    end
                end
            end
            q += 32
        end
    elseif T == 11 # Q3K
        d_all = gpu_f16(at(108), at(109))
        a1, a2, a3, a4 = gpu_q3k_scales(src, bo)
        scales = (a1, a2, a3, a4)
        q = 32; is = 0; o = 0; mask = 1
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    ai = is >> 2; sc = gpu_q3k_scale(scales[ai + 1], is)
                    dl = d_all * Float32(sc - Int8(32))
                    is += 1
                    for l in 0:15
                        i = l + 16 * half
                        v = Int((at(q + i) >> shift) & 3) - ((at(i) & mask) != 0 ? 0 : 4)
                        put(o, dl * Float32(v)); o += 1
                    end
                end
                mask <<= 1
            end
            q += 32
        end
    elseif T == 12 # Q4K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 16; o = 0
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                put(o + l, d1 * Float32(at(q + l) & 0x0f) - m1v)
                put(o + 32 + l, d2 * Float32(at(q + l) >> 4) - m2v)
            end
            q += 32; o += 64
        end
    elseif T == 13 # Q5K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 48; o = 0; u1 = UInt8(1); u2 = UInt8(2)
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                code = Int(at(q + l) & 0x0f) | ((at(16 + l) & u1) != 0 ? 16 : 0)
                put(o + l, d1 * Float32(code) - m1v)
                code2 = Int(at(q + l) >> 4) | ((at(16 + l) & u2) != 0 ? 16 : 0)
                put(o + 32 + l, d2 * Float32(code2) - m2v)
            end
            q += 32; o += 64; u1 <<= 2; u2 <<= 2
        end
    elseif T == 14 # Q6K
        d = gpu_f16(at(208), at(209))
        @inbounds for n in 0:1
            ql = 64 * n; qh = 128 + 32 * n; sc = 192 + 8 * n; yo = 128 * n
            for l in 0:31
                is = l >> 4
                q1 = (Int(at(ql + l) & 0x0f) | ((Int(at(qh + l)) & 3) << 4)) - 32
                q2 = (Int(at(ql + l + 32) & 0x0f) | (((Int(at(qh + l)) >> 2) & 3) << 4)) - 32
                q3 = (Int(at(ql + l) >> 4) | (((Int(at(qh + l)) >> 4) & 3) << 4)) - 32
                q4 = (Int(at(ql + l + 32) >> 4) | (((Int(at(qh + l)) >> 6) & 3) << 4)) - 32
                s0 = d * Float32(reinterpret(Int8, at(sc + is)))
                s1 = d * Float32(reinterpret(Int8, at(sc + is + 2)))
                s2 = d * Float32(reinterpret(Int8, at(sc + is + 4)))
                s3 = d * Float32(reinterpret(Int8, at(sc + is + 6)))
                put(yo + l, s0 * Float32(q1))
                put(yo + l + 32, s1 * Float32(q2))
                put(yo + l + 64, s2 * Float32(q3))
                put(yo + l + 96, s3 * Float32(q4))
            end
        end
    elseif T == 19 # IQ1S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qh = Int(at(34 + 2 * ib)) | (Int(at(35 + 2 * ib)) << 8)
            dl = d * Float32(2 * ((qh >> 12) & 7) + 1)
            delta = (qh & 0x8000) != 0 ? -1 : 1
            for l in 0:3
                gidx = Int(at(2 + 4 * ib + l)) | (((qh >> (3 * l)) & 7) << 8)
                grid = iq1s[gidx + 1]
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif T == 29 # IQ1M
        sc = (Int(at(48)) | (Int(at(49)) << 8), Int(at(50)) | (Int(at(51)) << 8),
              Int(at(52)) | (Int(at(53)) << 8), Int(at(54)) | (Int(at(55)) << 8))
        dbits = UInt16(((sc[1] >> 12) | ((sc[2] >> 8) & 0xf0) | ((sc[3] >> 4) & 0xf00) | (sc[4] & 0xf000)) & 0xffff)
        d = Float32(reinterpret(Float16, dbits))
        @inbounds for ib in 0:7
            for l in 0:3
                dl = d * Float32(2 * ((sc[(ib >> 1) + 1] >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1)
                qh = Int(at(32 + 2 * ib + (l >> 1))) >> (4 * (l & 1))
                gidx = Int(at(4 * ib + l)) | ((qh & 7) << 8)
                grid = iq1s[gidx + 1]
                delta = (qh & 8) != 0 ? -1 : 1
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif T == 16 # IQ2XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qs0 = 2 + 8 * ib
            aux = UInt32(at(qs0 + 4)) | (UInt32(at(qs0 + 5)) << 8) | (UInt32(at(qs0 + 6)) << 16) | (UInt32(at(qs0 + 7)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.25f0
            for l in 0:3
                grid = iq2xxsg[Int(at(qs0 + l)) + 1]
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sg))
                end
            end
        end
    elseif T == 17 # IQ2XS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(66 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(66 + ib) >> 4)) * 0.25f0
            for l in 0:3
                o = 2 + 2 * (4 * ib + l)
                q = Int(at(o)) | (Int(at(o + 1)) << 8)
                grid = iq2xsg[(q & 511) + 1]
                signs = Int(ksigns[((q >> 9) & 127) + 1])
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sg))
                end
            end
        end
    elseif T == 22 # IQ2S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(74 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(74 + ib) >> 4)) * 0.25f0
            for l in 0:3
                gidx = (Int(at(2 + 4 * ib + l)) | (((Int(at(66 + ib)) << (8 - 2 * l)) & 0x300))) & 1023
                grid = iq2sg[gidx + 1]
                sg = Int(at(34 + 4 * ib + l))
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (sg & (1 << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(gv) * sgn))
                end
            end
        end
    elseif T == 18 # IQ3XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            aux = UInt32(at(66 + 4 * ib)) | (UInt32(at(66 + 4 * ib + 1)) << 8) | (UInt32(at(66 + 4 * ib + 2)) << 16) | (UInt32(at(66 + 4 * ib + 3)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
            for l in 0:3
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                g1 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l)) + 1]
                g2 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l + 1)) + 1]
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (signs & (1 << j)) != 0 ? -1 : 1
                    s2 = (signs & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    put(o + j, db * Float32(Int(v1) * s1))
                    put(o + j + 4, db * Float32(Int(v2) * s2))
                end
            end
        end
    elseif T == 21 # IQ3S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db = d * Float32(1 + 2 * ((Int(at(106 + (ib >> 1))) >> (4 * (ib & 1))) & 0x0f))
            for l in 0:3
                hb = Int(at(66 + ib))
                gidx1 = (Int(at(2 + 8 * ib + 2 * l)) | ((hb << (8 - 2 * l)) & 256)) & 511
                gidx2 = (Int(at(2 + 8 * ib + 2 * l + 1)) | ((hb << (7 - 2 * l)) & 256)) & 511
                g1 = iq3sg[gidx1 + 1]
                g2 = iq3sg[gidx2 + 1]
                sg = Int(at(74 + 4 * ib + l))
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (sg & (1 << j)) != 0 ? -1 : 1
                    s2 = (sg & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    put(o + j, db * Float32(Int(v1) * s1))
                    put(o + j + 4, db * Float32(Int(v2) * s2))
                end
            end
        end
    elseif T == 23 # IQ4XS
        d = gpu_f16(at(0), at(1))
        sh = Int(at(2)) | (Int(at(3)) << 8)
        @inbounds for ib in 0:7
            ls = Int((at(4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0f) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * Float32(ls - 32)
            for j in 0:15
                q = at(8 + 16 * ib + j)
                put(32 * ib + j, dl * Float32(kv4nl[Int(q & 0x0f) + 1]))
                put(32 * ib + j + 16, dl * Float32(kv4nl[Int(q >> 4) + 1]))
            end
        end
    elseif T == 20 # IQ4NL
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:15
            q = at(2 + j)
            put(j, d * Float32(kv4nl[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(kv4nl[Int(q >> 4) + 1]))
        end
    elseif T == 39 # MXFP4
        d = gpu_mxfp4_scale(at(0))
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for j in 0:15
            q = at(1 + j)
            put(j, d * Float32(kf[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(kf[Int(q >> 4) + 1]))
        end
    elseif T == 40 # NVFP4
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for s in 0:3
            d = gpu_ue4m3(at(s))
            for j in 0:7
                q = at(4 + 8 * s + j)
                put(16 * s + j, d * Float32(kf[Int(q & 0x0f) + 1]))
                put(16 * s + j + 8, d * Float32(kf[Int(q >> 4) + 1]))
            end
        end
    elseif T == 141 # MXFP8
        d = gpu_e8m0(at(0))
        @inbounds for j in 0:31
            q = at(1 + j)
            put(j, (q == 0x80 ? -0.0f0 : gpu_f8(q)) * d)
        end
    else
        # placeholder for unimplemented types; CPU fallback handles them
        @inbounds for j in 0:31
            out[outbase + j + 1] = 0.0f0
        end
    end
    return nothing
end

@inline function gpu_dequant_block_ptr_dot(ptr::Ptr{UInt8}, bo::Int, scale::Float32, x, xoff::Int,
                                           ::Val{T}, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                           iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    acc = 0.0f0
    getb(i) = unsafe_load(ptr + i - 1)
    at(i) = getb(bo + i + 1)
    if T == 0 # F32, 32 values per thread
        @inbounds for j in 0:31
            o = bo + 4 * j + 1
            v = reinterpret(Float32, UInt32(getb(o)) | (UInt32(getb(o+1)) << 8) | (UInt32(getb(o+2)) << 16) | (UInt32(getb(o+3)) << 24))
            (acc += (v) * x[xoff + (j) + 1])
        end
    elseif T == 1 # F16
        @inbounds for j in 0:31
            (acc += (Float32(gpu_f16(at(2j), at(2j + 1)))) * x[xoff + (j) + 1])
        end
    elseif T == 30 # BF16
        @inbounds for j in 0:31
            (acc += (gpu_bf16(at(2j), at(2j + 1))) * x[xoff + (j) + 1])
        end
    elseif T == 43 # F8
        @inbounds for j in 0:31 (acc += (gpu_f8(at(j))) * x[xoff + (j) + 1]) end
    elseif T == 41 # Q1_0
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:127
            bit = (at(2 + (j >> 3)) >> (j & 7)) & 1
            (acc += (d * Float32(2 * Int(bit) - 1)) * x[xoff + (j) + 1])
        end
    elseif T == 42 || T == 142 # Q2_0/PQ2_0
        d = gpu_f16(at(0), at(1))
        nb = (T == 42 ? 18 : 34) - 2
        @inbounds for j in 0:(nb * 4 - 1)
            q = (at(2 + (j >> 2)) >> (2 * (j & 3))) & 3
            (acc += (d * Float32(Int(q) - 1)) * x[xoff + (j) + 1])
        end
    elseif T == 34 # TQ1_0
        d = gpu_f16(at(52), at(53))
        i = 0
        @inbounds for (base, width, count) in ((0, 32, 5), (32, 16, 5), (48, 4, 4))
            for trit in 0:(count - 1)
                for j in 0:(width - 1)
                    (acc += (d * gpu_tq1_trit(at(base + j), trit)) * x[xoff + (i) + 1]); i += 1
                end
            end
        end
    elseif T == 143 # PTQ1_0
        d = gpu_f16(at(26), at(27))
        o = 0
        @inbounds for n in 0:4, m in 0:15; (acc += (d * gpu_tq1_trit(at(m), n)) * x[xoff + (o) + 1]); o += 1; end
        @inbounds for n in 0:4, m in 0:7; (acc += (d * gpu_tq1_trit(at(16 + m), n)) * x[xoff + (o) + 1]); o += 1; end
        @inbounds for n in 0:3, j in 0:1; (acc += (d * gpu_tq1_trit(at(24 + j), n)) * x[xoff + (o) + 1]); o += 1; end
    elseif T == 35 # TQ2_0
        d = gpu_f16(at(64), at(65))
        @inbounds for j in 0:1
            for l in 0:3
                off = 32 * (j * 4 + l)
                for m in 0:31
                    c = (at(32 * j + m) >> (2 * l)) & 3
                    (acc += (d * Float32(Int(c) - 1)) * x[xoff + (off + m) + 1])
                end
            end
        end
    elseif T == 144 || T == 145 || T == 146 # TQ2_T/TQK6/TQK7
        d = gpu_f16(at(0), at(1))
        nqs = (T == 144 ? 32 : (T == 145 ? 24 : 28))
        @inbounds for t in 0:31
            s = gpu_tq_state(src, bo + 2, nqs, t)
            x = UInt32(s) * UInt32(0x9e3779b1)
            pa = Int((x >> 21) & 0x7ff) + 1
            pb = Int((x >> 10) & 0x7ff) + 1
            base = 4 * t
            (acc += (d * tqlut[2 * pa - 1]) * x[xoff + (base) + 1])
            (acc += (d * tqlut[2 * pa]) * x[xoff + (base + 1) + 1])
            (acc += (d * tqlut[2 * pb - 1]) * x[xoff + (base + 2) + 1])
            (acc += (d * tqlut[2 * pb]) * x[xoff + (base + 3) + 1])
        end
    elseif T == 2 || T == 3 || T == 6 || T == 7 # Q4_0/1 Q5_0/1
        high = (T == 6 || T == 7); offset = (T == 3 || T == 7)
        start = offset ? 4 : 2
        d = gpu_f16(at(0), at(1))
        offval = offset ? gpu_f16(at(2), at(3)) : 0.0f0
        qh = high ? (UInt32(at(start)) | (UInt32(at(start+1)) << 8) | (UInt32(at(start+2)) << 16) | (UInt32(at(start+3)) << 24)) : UInt32(0)
        qs = start + (high ? 4 : 0)
        zero = offset ? 0 : (high ? 16 : 8)
        @inbounds for j in 0:15
            q = at(qs + j)
            lo = Int(q & 0x0f) | (Int((qh >> j) & 1) * 16)
            hi = Int(q >> 4) | (Int((qh >> (j + 16)) & 1) * 16)
            (acc += (d * Float32(lo - zero) + offval) * x[xoff + (j) + 1])
            (acc += (d * Float32(hi - zero) + offval) * x[xoff + (j + 16) + 1])
        end
    elseif T == 8 || T == 9 # Q8_0 / Q8_1
        d = gpu_f16(at(0), at(1))
        start = T == 9 ? 4 : 2
        @inbounds for j in 0:31
            q = reinterpret(Int8, at(start + j))
            (acc += (d * Float32(q)) * x[xoff + (j) + 1])
        end
    elseif T == 15 # Q8K
        d = reinterpret(Float32, UInt32(at(0)) | (UInt32(at(1)) << 8) | (UInt32(at(2)) << 16) | (UInt32(at(3)) << 24))
        @inbounds for j in 0:255
            (acc += (d * Float32(reinterpret(Int8, at(4 + j)))) * x[xoff + (j) + 1])
        end
    elseif T == 10 # Q2K
        d = gpu_f16(at(80), at(81)); mn = gpu_f16(at(82), at(83))
        q = 16; is = 0; o = 0
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    s = at(is); is += 1
                    dl = d * Float32(s & 0x0f); ml = mn * Float32(s >> 4)
                    for l in 0:15
                        code = (at(q + l + 16 * half) >> shift) & 3
                        (acc += (dl * Float32(code) - ml) * x[xoff + (o) + 1]); o += 1
                    end
                end
            end
            q += 32
        end
    elseif T == 11 # Q3K
        d_all = gpu_f16(at(108), at(109))
        a1, a2, a3, a4 = gpu_q3k_scales(src, bo)
        scales = (a1, a2, a3, a4)
        q = 32; is = 0; o = 0; mask = 1
        @inbounds for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    ai = is >> 2; sc = gpu_q3k_scale(scales[ai + 1], is)
                    dl = d_all * Float32(sc - Int8(32))
                    is += 1
                    for l in 0:15
                        i = l + 16 * half
                        v = Int((at(q + i) >> shift) & 3) - ((at(i) & mask) != 0 ? 0 : 4)
                        (acc += (dl * Float32(v)) * x[xoff + (o) + 1]); o += 1
                    end
                end
                mask <<= 1
            end
            q += 32
        end
    elseif T == 12 # Q4K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 16; o = 0
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                (acc += (d1 * Float32(at(q + l) & 0x0f) - m1v) * x[xoff + (o + l) + 1])
                (acc += (d2 * Float32(at(q + l) >> 4) - m2v) * x[xoff + (o + 32 + l) + 1])
            end
            q += 32; o += 64
        end
    elseif T == 13 # Q5K
        d = gpu_f16(at(0), at(1)); mn = gpu_f16(at(2), at(3))
        q = 48; o = 0; u1 = UInt8(1); u2 = UInt8(2)
        @inbounds for j in 0:3
            s1, m1 = gpu_scale_min_k4(2 * j, src, bo + 4)
            s2, m2 = gpu_scale_min_k4(2 * j + 1, src, bo + 4)
            d1 = d * Float32(s1); m1v = mn * Float32(m1)
            d2 = d * Float32(s2); m2v = mn * Float32(m2)
            for l in 0:31
                code = Int(at(q + l) & 0x0f) | ((at(16 + l) & u1) != 0 ? 16 : 0)
                (acc += (d1 * Float32(code) - m1v) * x[xoff + (o + l) + 1])
                code2 = Int(at(q + l) >> 4) | ((at(16 + l) & u2) != 0 ? 16 : 0)
                (acc += (d2 * Float32(code2) - m2v) * x[xoff + (o + 32 + l) + 1])
            end
            q += 32; o += 64; u1 <<= 2; u2 <<= 2
        end
    elseif T == 14 # Q6K
        d = gpu_f16(at(208), at(209))
        @inbounds for n in 0:1
            ql = 64 * n; qh = 128 + 32 * n; sc = 192 + 8 * n; yo = 128 * n
            for l in 0:31
                is = l >> 4
                q1 = (Int(at(ql + l) & 0x0f) | ((Int(at(qh + l)) & 3) << 4)) - 32
                q2 = (Int(at(ql + l + 32) & 0x0f) | (((Int(at(qh + l)) >> 2) & 3) << 4)) - 32
                q3 = (Int(at(ql + l) >> 4) | (((Int(at(qh + l)) >> 4) & 3) << 4)) - 32
                q4 = (Int(at(ql + l + 32) >> 4) | (((Int(at(qh + l)) >> 6) & 3) << 4)) - 32
                s0 = d * Float32(reinterpret(Int8, at(sc + is)))
                s1 = d * Float32(reinterpret(Int8, at(sc + is + 2)))
                s2 = d * Float32(reinterpret(Int8, at(sc + is + 4)))
                s3 = d * Float32(reinterpret(Int8, at(sc + is + 6)))
                (acc += (s0 * Float32(q1)) * x[xoff + (yo + l) + 1])
                (acc += (s1 * Float32(q2)) * x[xoff + (yo + l + 32) + 1])
                (acc += (s2 * Float32(q3)) * x[xoff + (yo + l + 64) + 1])
                (acc += (s3 * Float32(q4)) * x[xoff + (yo + l + 96) + 1])
            end
        end
    elseif T == 19 # IQ1S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qh = Int(at(34 + 2 * ib)) | (Int(at(35 + 2 * ib)) << 8)
            dl = d * Float32(2 * ((qh >> 12) & 7) + 1)
            delta = (qh & 0x8000) != 0 ? -1 : 1
            for l in 0:3
                gidx = Int(at(2 + 4 * ib + l)) | (((qh >> (3 * l)) & 7) << 8)
                grid = iq1s[gidx + 1]
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    (acc += (dl * 0.125f0 * Float32(8 * Int(g) + delta)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 29 # IQ1M
        sc = (Int(at(48)) | (Int(at(49)) << 8), Int(at(50)) | (Int(at(51)) << 8),
              Int(at(52)) | (Int(at(53)) << 8), Int(at(54)) | (Int(at(55)) << 8))
        dbits = UInt16(((sc[1] >> 12) | ((sc[2] >> 8) & 0xf0) | ((sc[3] >> 4) & 0xf00) | (sc[4] & 0xf000)) & 0xffff)
        d = Float32(reinterpret(Float16, dbits))
        @inbounds for ib in 0:7
            for l in 0:3
                dl = d * Float32(2 * ((sc[(ib >> 1) + 1] >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1)
                qh = Int(at(32 + 2 * ib + (l >> 1))) >> (4 * (l & 1))
                gidx = Int(at(4 * ib + l)) | ((qh & 7) << 8)
                grid = iq1s[gidx + 1]
                delta = (qh & 8) != 0 ? -1 : 1
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    (acc += (dl * 0.125f0 * Float32(8 * Int(g) + delta)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 16 # IQ2XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            qs0 = 2 + 8 * ib
            aux = UInt32(at(qs0 + 4)) | (UInt32(at(qs0 + 5)) << 8) | (UInt32(at(qs0 + 6)) << 16) | (UInt32(at(qs0 + 7)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.25f0
            for l in 0:3
                grid = iq2xxsg[Int(at(qs0 + l)) + 1]
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    (acc += (db * Float32(Int(gv) * sg)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 17 # IQ2XS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(66 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(66 + ib) >> 4)) * 0.25f0
            for l in 0:3
                o = 2 + 2 * (4 * ib + l)
                q = Int(at(o)) | (Int(at(o + 1)) << 8)
                grid = iq2xsg[(q & 511) + 1]
                signs = Int(ksigns[((q >> 9) & 127) + 1])
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sg = (signs & (1 << j)) != 0 ? -1 : 1
                    (acc += (db * Float32(Int(gv) * sg)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 22 # IQ2S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(74 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(74 + ib) >> 4)) * 0.25f0
            for l in 0:3
                gidx = (Int(at(2 + 4 * ib + l)) | (((Int(at(66 + ib)) << (8 - 2 * l)) & 0x300))) & 1023
                grid = iq2sg[gidx + 1]
                sg = Int(at(34 + 4 * ib + l))
                db = l < 2 ? db0 : db1
                for j in 0:7
                    gv = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (sg & (1 << j)) != 0 ? -1 : 1
                    (acc += (db * Float32(Int(gv) * sgn)) * x[xoff + (32 * ib + 8 * l + j) + 1])
                end
            end
        end
    elseif T == 18 # IQ3XXS
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            aux = UInt32(at(66 + 4 * ib)) | (UInt32(at(66 + 4 * ib + 1)) << 8) | (UInt32(at(66 + 4 * ib + 2)) << 16) | (UInt32(at(66 + 4 * ib + 3)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
            for l in 0:3
                signs = Int(ksigns[Int((aux >> (7 * l)) & 127) + 1])
                g1 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l)) + 1]
                g2 = iq3xxsg[Int(at(2 + 8 * ib + 2 * l + 1)) + 1]
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (signs & (1 << j)) != 0 ? -1 : 1
                    s2 = (signs & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    (acc += (db * Float32(Int(v1) * s1)) * x[xoff + (o + j) + 1])
                    (acc += (db * Float32(Int(v2) * s2)) * x[xoff + (o + j + 4) + 1])
                end
            end
        end
    elseif T == 21 # IQ3S
        d = gpu_f16(at(0), at(1))
        @inbounds for ib in 0:7
            db = d * Float32(1 + 2 * ((Int(at(106 + (ib >> 1))) >> (4 * (ib & 1))) & 0x0f))
            for l in 0:3
                hb = Int(at(66 + ib))
                gidx1 = (Int(at(2 + 8 * ib + 2 * l)) | ((hb << (8 - 2 * l)) & 256)) & 511
                gidx2 = (Int(at(2 + 8 * ib + 2 * l + 1)) | ((hb << (7 - 2 * l)) & 256)) & 511
                g1 = iq3sg[gidx1 + 1]
                g2 = iq3sg[gidx2 + 1]
                sg = Int(at(74 + 4 * ib + l))
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (sg & (1 << j)) != 0 ? -1 : 1
                    s2 = (sg & (1 << (j + 4))) != 0 ? -1 : 1
                    v1 = reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))
                    v2 = reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))
                    (acc += (db * Float32(Int(v1) * s1)) * x[xoff + (o + j) + 1])
                    (acc += (db * Float32(Int(v2) * s2)) * x[xoff + (o + j + 4) + 1])
                end
            end
        end
    elseif T == 23 # IQ4XS
        d = gpu_f16(at(0), at(1))
        sh = Int(at(2)) | (Int(at(3)) << 8)
        @inbounds for ib in 0:7
            ls = Int((at(4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0f) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * Float32(ls - 32)
            for j in 0:15
                q = at(8 + 16 * ib + j)
                (acc += (dl * Float32(kv4nl[Int(q & 0x0f) + 1])) * x[xoff + (32 * ib + j) + 1])
                (acc += (dl * Float32(kv4nl[Int(q >> 4) + 1])) * x[xoff + (32 * ib + j + 16) + 1])
            end
        end
    elseif T == 20 # IQ4NL
        d = gpu_f16(at(0), at(1))
        @inbounds for j in 0:15
            q = at(2 + j)
            (acc += (d * Float32(kv4nl[Int(q & 0x0f) + 1])) * x[xoff + (j) + 1])
            (acc += (d * Float32(kv4nl[Int(q >> 4) + 1])) * x[xoff + (j + 16) + 1])
        end
    elseif T == 39 # MXFP4
        d = gpu_mxfp4_scale(at(0))
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for j in 0:15
            q = at(1 + j)
            (acc += (d * Float32(kf[Int(q & 0x0f) + 1])) * x[xoff + (j) + 1])
            (acc += (d * Float32(kf[Int(q >> 4) + 1])) * x[xoff + (j + 16) + 1])
        end
    elseif T == 40 # NVFP4
        kf = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
        @inbounds for s in 0:3
            d = gpu_ue4m3(at(s))
            for j in 0:7
                q = at(4 + 8 * s + j)
                (acc += (d * Float32(kf[Int(q & 0x0f) + 1])) * x[xoff + (16 * s + j) + 1])
                (acc += (d * Float32(kf[Int(q >> 4) + 1])) * x[xoff + (16 * s + j + 8) + 1])
            end
        end
    elseif T == 141 # MXFP8
        d = gpu_e8m0(at(0))
        @inbounds for j in 0:31
            q = at(1 + j)
            (acc += ((q == 0x80 ? -0.0f0 : gpu_f8(q)) * d) * x[xoff + (j) + 1])
        end
    else
        # unsupported type
    end
    return acc * scale
end

# Fused quantized GEMV: one workgroup (32 lanes) per output row. Lane 0 dequantizes
# each block into shared local memory; all lanes dot with x. Avoids the global
# scratch dequant buffer traffic of dequant_rows + f32_matvec.
@kernel function fused_quant_matvec_kernel!(out, src, src_base::Int, x, cols::Int, rows::Int,
                                            bpr::Int, bb::Int, be::Int, scale::Float32,
                                            ::Val{T}, iq1s, iq2xsg, iq2xxsg, iq2sg,
                                            iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    gid = Int(@index(Global, Linear)) - 1
    tid = Int(@index(Local, Linear)) - 1
    blk = gid ÷ 32
    red = @localmem Float32 (32,)
    s = 0.0f0
    if bpr <= 32
        rpw = max(1, 32 ÷ bpr)
        lane_row = tid ÷ bpr
        lane_b = tid % bpr
        row = blk * rpw + lane_row
        if lane_row < rpw && row < rows
            s = gpu_dequant_block_dot(src, src_base + row * bpr * bb + lane_b * bb, scale, x,
                                      lane_b * be, Val(T), iq1s, iq2xsg, iq2xxsg, iq2sg,
                                      iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
        end
        red[tid + 1] = s
        @synchronize()
        if lane_row < rpw && row < rows && lane_b == 0
            acc = 0.0f0
            @inbounds for j in 0:(bpr - 1)
                acc += red[tid + 1 + j]
            end
            @inbounds out[row + 1] = acc
        end
    else
        row = blk
        if row < rows
            base = src_base + row * bpr * bb
            for b in tid:32:(bpr - 1)
                s += gpu_dequant_block_dot(src, base + b * bb, scale, x, b * be, Val(T),
                                           iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                           ksigns, kv4nl, tqlut)
            end
        end
        red[tid + 1] = s
        @synchronize()
        if row < rows && tid == 0
            acc = 0.0f0
            @inbounds for j in 1:32
                acc += red[j]
            end
            @inbounds out[row + 1] = acc
        end
    end
    return
end

@kernel function fused_quant_matmul_kernel!(out, src, src_base::Int, x, idxs, idx_off::Int,
                                            cols::Int, rows::Int, mt::Int, out_rows::Int,
                                            use_idx::Bool, bpr::Int, bb::Int, be::Int,
                                            scale::Float32, ::Val{T}, iq1s, iq2xsg, iq2xxsg,
                                            iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    gid = Int(@index(Global, Linear)) - 1
    tid = gid & 31
    pair = gid ÷ 32
    total = rows * mt
    red = @localmem Float32 (32,)
    pair < total || return
    r = pair % mt
    row = pair ÷ mt
    xbase = use_idx ? Int(idxs[idx_off + r + 1]) * cols : r * cols
    s = 0.0f0
    base = src_base + row * bpr * bb
    for b in tid:32:(bpr - 1)
        s += gpu_dequant_block_dot(src, base + b * bb, scale, x, xbase + b * be, Val(T),
                                   iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                   ksigns, kv4nl, tqlut)
    end
    red[tid + 1] = s
    @synchronize()
    if tid == 0
        acc = 0.0f0
        @inbounds for j in 1:32
            acc += red[j]
        end
        @inbounds out[r * out_rows + row + 1] = acc
    end
    return
end

@kernel function dequant_rows_kernel!(out, src, src_base::Int, row_start::Int, nrows::Int, cols::Int,
                                      ::Val{T}, be::Int, bb::Int, bpr::Int, scale::Float32,
                                      iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut) where T
    gi = @index(Global, NTuple)
    b = Int(gi[1]) - 1
    r = Int(gi[2]) - 1
    if r < nrows
        srcrow = src_base + (row_start + r) * bpr * bb
        outbase = r * cols + b * be
        @inbounds gpu_dequant_block!(out, outbase, Val(T), src, srcrow + b * bb, scale,
                                     iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg, ksigns, kv4nl, tqlut)
    end
    return nothing
end

# --- simple F32 kernels ---
@kernel function f32_matvec_kernel!(out, X, x, K::Int, N::Int, out_off::Int)
    row = Int(@index(Global)) - 1
    row < N || return
    s = 0.0f0
    xbase = 0
    xbase = 0
    @inbounds @simd for k in 0:(K - 1)
        s += X[row * K + k + 1] * x[k + 1]
    end
    @inbounds out[out_off + row + 1] = s
    return
end

@kernel function f32_matmul_parallel_kernel!(out, X, x, K::Int, N::Int, nt::Int, out_off::Int)
    gid = Int(@index(Global, Linear)) - 1
    pair = gid ÷ 128
    tid = gid & 127
    total = N * nt
    red = @localmem Float32 (128,)
    if pair < total
        row = pair % N
        t = pair ÷ N
        s = 0.0f0
        xb = row * K
        tb = t * K
        @inbounds for k in tid:128:(K - 1)
            s += X[xb + k + 1] * x[tb + k + 1]
        end
        red[tid + 1] = s
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        if tid == 0
            @inbounds out[t * N + out_off + row + 1] = red[1]
        end
    end
    return
end

@kernel function f32_matmul_kernel!(out, X, x, K::Int, N::Int, nt::Int, out_off::Int)
    gi = @index(Global, NTuple)
    row = Int(gi[1]) - 1
    t = Int(gi[2]) - 1
    if t < nt
        s = 0.0f0
        @inbounds for k in 0:(K - 1)
            s += X[row * K + k + 1] * x[t * K + k + 1]
        end
        @inbounds out[t * N + out_off + row + 1] = s
    end
    return
end

@kernel function f32_matmul_idx_kernel!(out, X, x, idxs, idx_off::Int, K::Int, N::Int, nt::Int, out_off::Int)
    gi = @index(Global, NTuple)
    row = Int(gi[1]) - 1
    t = Int(gi[2]) - 1
    if t < nt
        tok = Int(idxs[idx_off + t + 1])
        s = 0.0f0
        @inbounds @simd for k in 0:(K - 1)
            s += X[row * K + k + 1] * x[tok * K + k + 1]
        end
        @inbounds out[t * N + out_off + row + 1] = s
    end
    return
end

@kernel function scatter_add_cols_kernel!(y, src, idxs, weights, idx_off::Int, rows::Int, m::Int)
    gi = @index(Global, NTuple)
    row = Int(gi[1]) - 1
    t = Int(gi[2]) - 1
    if t < m && row < rows
        tok = Int(idxs[idx_off + t + 1])
        w = weights[idx_off + t + 1]
        @inbounds y[tok * rows + row + 1] += w * src[t * rows + row + 1]
    end
    return
end

@kernel function shared_add_kernel!(y, sh, gate, n::Int, nt::Int, has_gate::Bool)
    i = Int(@index(Global)) - 1
    if i < n * nt
        t = i ÷ n
        j = i % n
        s = has_gate ? 1.0f0 / (1.0f0 + exp(-gate[t + 1])) : 1.0f0
        @inbounds y[i + 1] += s * sh[i + 1]
    end
    return
end

@kernel function mtp_pack_eh_kernel!(x, en, hn, n::Int, hc::Int, Tp::Int)
    idx = Int(@index(Global)) - 1
    w = 2 * n
    if idx < Tp * hc * w
        row = idx ÷ w
        j = idx % w
        t = row ÷ hc
        s = row % hc
        if j < n
            @inbounds x[idx + 1] = en[t * n + j + 1]
        else
            @inbounds x[idx + 1] = hn[(t * hc + s) * n + (j - n) + 1]
        end
    end
    return
end

@kernel function hc_mix_batch_kernel!(mixed, xn, up, n::Int, hc::Int, nt::Int)
    i = Int(@index(Global)) - 1
    if i < n * nt
        t = i ÷ n
        j = i % n
        acc = 0.0f0
        hcf = Float32(hc)
        base = t * hc * n + j
        @inbounds for sc in 0:(hc - 1)
            off = base + sc * n
            acc += xn[off + 1] * (1.0f0 / (1.0f0 + exp(-up[off + 1]))) / hcf
        end
        @inbounds mixed[i + 1] = acc
    end
    return
end

@kernel function hc_write_batch_kernel!(r, out, inj, n::Int, hc::Int, nt::Int)
    idx = Int(@index(Global)) - 1
    if idx < n * hc * nt
        t = idx ÷ (n * hc)
        rem = idx % (n * hc)
        sc = rem ÷ n
        j = rem % n
        hcf = Float32(hc)
        w = 2.0f0 / (1.0f0 + exp(-inj[t * hc + sc + 1] / hcf))
        @inbounds r[t * hc * n + sc * n + j + 1] += out[t * n + j + 1] * w
    end
    return
end

@kernel function l2_norm_heads_batch_kernel!(x, d::Int, nh::Int, eps::Float32, xoff::Int)
    gi = @index(Global, NTuple)
    h = Int(gi[1]) - 1
    t = Int(gi[2]) - 1
    if h < nh
        off = xoff + (t * nh + h) * d
        sm = 0.0f0
        @inbounds for i in 0:(d - 1); sm += x[off + i + 1]^2; end
        inv = 1.0f0 / max(sqrt(sm), eps)
        @inbounds for i in 0:(d - 1); x[off + i + 1] *= inv; end
    end
    return
end

@kernel function l2_norm_heads_batch_t_kernel!(x, d::Int, nh::Int, eps::Float32, T::Int, stride::Int)
    gi = @index(Global, NTuple)
    h = Int(gi[1]) - 1
    t = Int(gi[2]) - 1
    if h < nh && t >= 0 && t < T
        off = t * stride + h * d
        sm = 0.0f0
        @inbounds for i in 0:(d - 1); sm += x[off + i + 1]^2; end
        inv = 1.0f0 / max(sqrt(sm), eps)
        @inbounds for i in 0:(d - 1); x[off + i + 1] *= inv; end
    end
    return
end

@kernel function copy_slice_kernel!(dst, doff::Int, src, soff::Int, n::Int)
    i = Int(@index(Global)) - 1
    if i < n
        @inbounds dst[doff + i + 1] = src[soff + i + 1]
    end
    return
end

@kernel function saxpy_kernel!(y, src, w::Float32, n::Int)
    i = Int(@index(Global))
    if i <= n
        @inbounds y[i] += w * src[i]
    end
    return
end

@kernel function sigmoid_saxpy_kernel!(y, src, gate, n::Int)
    i = Int(@index(Global))
    if i <= n
        @inbounds g = gate[1]
        y[i] += (1.0f0 / (1.0f0 + exp(-g))) * src[i]
    end
    return
end

@kernel function add_inplace_kernel!(a, b, n::Int)
    i = Int(@index(Global))
    i <= n && (@inbounds a[i] += b[i])
    return
end

@kernel function scale_inplace_kernel!(a, sc::Float32, n::Int)
    i = Int(@index(Global))
    i <= n && (@inbounds a[i] *= sc)
    return
end

@kernel function zero_kernel!(a, n::Int)
    i = Int(@index(Global))
    i <= n && (@inbounds a[i] = 0.0f0)
    return
end

@kernel function copy_kernel!(dst, doff::Int, src, soff::Int, n::Int)
    i = Int(@index(Global))
    i <= n && (@inbounds dst[doff + i] = src[soff + i])
    return
end

const CPU_MOE_MAX_BE = 256

@kernel function cpu_moe_gateup_kernel!(act, gptrs, uptrs, h, tokidx, rows::Int, cols::Int, bpr::Int,
                                        bb::Int, be::Int, scale::Float32, ::Val{T},
                                        iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                        ksigns, kv4nl, tqlut) where T
    wi = Int(@index(Global)) - 1
    r = wi ÷ rows
    row = wi % rows
    ptrg = gptrs[r + 1]
    ptru = uptrs[r + 1]
    tok = Int(tokidx[r + 1])
    xbase = tok * cols
    sg = 0.0f0
    su = 0.0f0
    base = row * bpr * bb
    @inbounds for b in 0:(bpr - 1)
        sg += gpu_dequant_block_ptr_dot(ptrg, base + b * bb, scale, h, xbase + b * be, Val(T),
                                        iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                        ksigns, kv4nl, tqlut)
        su += gpu_dequant_block_ptr_dot(ptru, base + b * bb, scale, h, xbase + b * be, Val(T),
                                        iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                        ksigns, kv4nl, tqlut)
    end
    @inbounds act[wi + 1] = (sg / (1.0f0 + exp(-sg))) * su
    return
end

@kernel function cpu_moe_down_kernel!(yroute, dptrs, act, rows::Int, cols::Int, bpr::Int,
                                      bb::Int, be::Int, scale::Float32, ::Val{T},
                                      iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                      ksigns, kv4nl, tqlut) where T
    wi = Int(@index(Global)) - 1
    r = wi ÷ rows
    row = wi % rows
    ptrd = dptrs[r + 1]
    abase = r * cols
    s = 0.0f0
    base = row * bpr * bb
    @inbounds for b in 0:(bpr - 1)
        s += gpu_dequant_block_ptr_dot(ptrd, base + b * bb, scale, act, abase + b * be, Val(T),
                                       iq1s, iq2xsg, iq2xxsg, iq2sg, iq3xxsg, iq3sg,
                                       ksigns, kv4nl, tqlut)
    end
    @inbounds yroute[wi + 1] = s
    return
end

@kernel function rms_norm_rows_kernel!(out, x, w, rows::Int, n::Int, eps::Float32, wrep::Int)
    r = Int(@index(Global)) - 1
    r < rows || return
    xb = r * n
    ob = r * n
    wb = (wrep > 0 ? mod(r, wrep) : 0) * n
    s = 0.0f0
    @inbounds for i in 0:(n - 1)
        v = x[xb + i + 1]
        s += v * v
    end
    sc = 1.0f0 / sqrt(s / Float32(n) + eps)
    @inbounds for i in 0:(n - 1)
        out[ob + i + 1] = x[xb + i + 1] * sc * w[wb + i + 1]
    end
    return
end

@kernel function rms_norm_strided_kernel!(out, x, xoff::Int, xstride::Int, w, rows::Int, n::Int, eps::Float32, wrep::Int)
    r = Int(@index(Global)) - 1
    r < rows || return
    xb = r * xstride + xoff
    ob = r * n
    wb = (wrep > 0 ? mod(r, wrep) : 0) * n
    s = 0.0f0
    @inbounds for i in 0:(n - 1)
        v = x[xb + i + 1]
        s += v * v
    end
    sc = 1.0f0 / sqrt(s / Float32(n) + eps)
    @inbounds for i in 0:(n - 1)
        out[ob + i + 1] = x[xb + i + 1] * sc * w[wb + i + 1]
    end
    return
end

@kernel function rms_norm_rows_parallel_kernel!(out, x, w, rows::Int, n::Int, eps::Float32, wrep::Int)
    gid = Int(@index(Global, Linear)) - 1
    row = gid ÷ 128
    tid = gid & 127
    red = @localmem Float32 (128,)
    if row < rows
        xb = row * n
        s = 0.0f0
        @inbounds for i in tid:128:(n - 1)
            v = x[xb + i + 1]
            s += v * v
        end
        red[tid + 1] = s
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        sc = 1.0f0 / sqrt(red[1] / Float32(n) + eps)
        wb = (wrep > 0 ? mod(row, wrep) : 0) * n
        @inbounds for i in tid:128:(n - 1)
            out[xb + i + 1] = x[xb + i + 1] * sc * w[wb + i + 1]
        end
    end
    return
end

@kernel function rms_norm_strided_parallel_kernel!(out, x, xoff::Int, xstride::Int, w,
                                                   rows::Int, n::Int, eps::Float32, wrep::Int)
    gid = Int(@index(Global, Linear)) - 1
    row = gid ÷ 128
    tid = gid & 127
    red = @localmem Float32 (128,)
    if row < rows
        xb = row * xstride + xoff
        s = 0.0f0
        @inbounds for i in tid:128:(n - 1)
            v = x[xb + i + 1]
            s += v * v
        end
        red[tid + 1] = s
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        sc = 1.0f0 / sqrt(red[1] / Float32(n) + eps)
        wb = (wrep > 0 ? mod(row, wrep) : 0) * n
        ob = row * n
        @inbounds for i in tid:128:(n - 1)
            out[ob + i + 1] = x[xb + i + 1] * sc * w[wb + i + 1]
        end
    end
    return
end

@kernel function l2_norm_heads_kernel!(x, d::Int, nh::Int, eps::Float32)
    h = Int(@index(Global)) - 1
    h < nh || return
    off = h * d
    s = 0.0f0
    @inbounds for i in 0:(d - 1); s += x[off + i + 1]^2; end
    inv = 1.0f0 / max(sqrt(s), eps)
    @inbounds for i in 0:(d - 1); x[off + i + 1] *= inv; end
    return
end

@kernel function rope_heads_kernel!(x, hd::Int, nheads::Int, nrot::Int, base::Float32,
                                    pos::Int, pos_offset::Int)
    gi = @index(Global, NTuple)
    h = Int(gi[1]) - 1
    i = Int(gi[2]) - 1
    (h >= nheads || i >= nrot ÷ 2) && return
    p = pos + pos_offset
    theta = Float64(p) * (Float64(base) ^ (-2.0 * i / nrot))
    s = Float32(sin(theta)); c = Float32(cos(theta))
    half = nrot >> 1
    off = h * hd
    @inbounds begin
        a = x[off + i + 1]; b = x[off + i + half + 1]
        x[off + i + 1] = a * c - b * s
        x[off + i + half + 1] = a * s + b * c
    end
    return
end

@kernel function rope_heads_mrope_kernel!(x, hd::Int, nheads::Int, nrot::Int, base::Float32,
                                           p0::Int, p1::Int, p2::Int, p3::Int,
                                           s0::Int, s1::Int, s2::Int, s3::Int)
    gi = @index(Global, NTuple)
    h = Int(gi[1]) - 1
    i = Int(gi[2]) - 1
    (h >= nheads || i >= nrot ÷ 2) && return
    period = s0 + s1 + s2 + s3
    j = period == 0 ? i : i % period
    axis = j % 3
    section = j ÷ 3
    sec = if (axis == 0 && section < s0)
        0
    elseif (axis == 1 && section < s1)
        1
    elseif (axis == 2 && section < s2)
        2
    elseif (axis == 3 && section < s3)
        3
    else
        3
    end
    pos = sec == 0 ? p0 : sec == 1 ? p1 : sec == 2 ? p2 : p3
    theta = Float64(pos) * (Float64(base) ^ (-2.0 * i / nrot))
    sn = Float32(sin(theta)); c = Float32(cos(theta))
    half = nrot >> 1
    off = h * hd
    @inbounds begin
        a = x[off + i + 1]; b = x[off + i + half + 1]
        x[off + i + 1] = a * c - b * sn
        x[off + i + half + 1] = a * sn + b * c
    end
    return
end

@kernel function silu_mul_kernel!(a, u, n::Int)
    i = Int(@index(Global))
    if i <= n
        @inbounds x = a[i]
        a[i] = x / (1.0f0 + exp(-x)) * u[i]
    end
    return
end

@kernel function hc_silu_kernel!(x, sc::Float32, n::Int)
    i = Int(@index(Global))
    if i <= n
        @inbounds v = x[i] * sc
        x[i] = v / (1.0f0 + exp(-v))
    end
    return
end

@kernel function hc_mix_kernel!(mixed, xn, up, n::Int, hc::Int)
    j = Int(@index(Global)) - 1
    j < n || return
    acc = 0.0f0
    hcf = Float32(hc)
    @inbounds for s in 0:(hc - 1)
        acc += xn[s * n + j + 1] * (1.0f0 / (1.0f0 + exp(-up[s * n + j + 1]))) / hcf
    end
    @inbounds mixed[j + 1] = acc
    return
end

@kernel function hc_write_kernel!(r, out, inj, n::Int, hc::Int)
    idx = Int(@index(Global)) - 1
    (idx >= n * hc) && return
    sc = idx ÷ n; j = idx % n
    hcf = Float32(hc)
    @inbounds w = 2.0f0 / (1.0f0 + exp(-inj[sc + 1] / hcf))
    @inbounds r[sc * n + j + 1] += out[j + 1] * w
    return
end

@kernel function hc_write_from_stack_kernel!(r, out, inj, n::Int, hc::Int)
    # out points to stack-like output? same as hc_write; kept for clarity.
    idx = Int(@index(Global)) - 1
    (idx >= n * hc) && return
    sc = idx ÷ n; j = idx % n
    hcf = Float32(hc)
    @inbounds w = 2.0f0 / (1.0f0 + exp(-inj[sc + 1] / hcf))
    @inbounds r[sc * n + j + 1] += out[j + 1] * w
    return
end

@kernel function conv_silu_kernel!(qkv, conv, w, y, channels::Int, kw::Int, nn::Int, eps::Float32,
                                   qkv_off::Int=0, y_off::Int=0)
    ch = Int(@index(Global)) - 1
    ch < channels || return
    acc = 0.0f0
    @inbounds for k in 0:(kw - 2)
        acc += conv[k * channels + ch + 1] * w[ch * kw + k + 1]
    end
    acc += qkv[qkv_off + ch + 1] * w[ch * kw + kw]
    @inbounds y[y_off + ch + 1] = acc / (1.0f0 + exp(-acc))
    @inbounds if kw >= 2
        for k in 0:(kw - 3)
            conv[k * channels + ch + 1] = conv[(k + 1) * channels + ch + 1]
        end
        conv[(kw - 2) * channels + ch + 1] = qkv[qkv_off + ch + 1]
    end
    return
end

@kernel function ssm_gates_kernel!(beta_g, decay_g, beta_raw, alpha_raw, dt_bias, a, nv::Int,
                                   beta_off::Int=0, alpha_off::Int=0, g_off::Int=0)
    i = Int(@index(Global)) - 1
    i < nv || return
    @inbounds begin
        beta_g[g_off + i + 1] = 1.0f0 / (1.0f0 + exp(-beta_raw[beta_off + i + 1]))
        x = alpha_raw[alpha_off + i + 1] + dt_bias[i + 1]
        sp = x > 20.0f0 ? x : log1p(exp(x))
        decay_g[g_off + i + 1] = exp(sp * a[i + 1])
    end
    return
end

@kernel function deltanet_update_kernel!(o, s, beta_g, decay_g, y, nk::Int, nv::Int, dv::Int, dk::Int,
                                         k_interleave::Bool, scale::Float32, qkv_off::Int,
                                         gate_off::Int=0, y_off::Int=0, o_off::Int=0)
    gi = @index(Global, NTuple)
    vh = Int(gi[1]) - 1
    j = Int(gi[2]) - 1
    (vh >= nv || j >= dv) && return
    kh = k_interleave ? vh ÷ (nv ÷ nk) : vh % nk
    qoff = y_off + kh * dk
    koff = y_off + nk * dk + kh * dk
    voff = y_off + 2 * nk * dk + vh * dv
    sm_off = (vh * dv + j) * dk
    decay = decay_g[gate_off + vh + 1]
    beta = beta_g[gate_off + vh + 1]
    @inbounds begin
        sk = 0.0f0
        for i in 0:(dk - 1)
            s[sm_off + i + 1] *= decay
        end
        for i in 0:(dk - 1)
            sk += s[sm_off + i + 1] * y[koff + i + 1]
        end
        d = beta * (y[voff + j + 1] - sk)
        for i in 0:(dk - 1)
            s[sm_off + i + 1] += d * y[koff + i + 1]
        end
        acc = 0.0f0
        for i in 0:(dk - 1)
            acc += s[sm_off + i + 1] * y[qoff + i + 1]
        end
        o[o_off + vh * dv + j + 1] = acc * scale
    end
    return
end

@kernel function conv_silu_batch_kernel!(qkv, conv, w, y, channels::Int, kw::Int, T::Int)
    ch = Int(@index(Global)) - 1
    ch < channels || return
    @inbounds begin
        for t in 0:(T - 1)
            acc = 0.0f0
            for k in 0:(kw - 2)
                acc += conv[k * channels + ch + 1] * w[ch * kw + k + 1]
            end
            xv = qkv[t * channels + ch + 1]
            acc += xv * w[ch * kw + kw]
            y[t * channels + ch + 1] = acc / (1.0f0 + exp(-acc))
            for k in 0:(kw - 3)
                conv[k * channels + ch + 1] = conv[(k + 1) * channels + ch + 1]
            end
            conv[(kw - 2) * channels + ch + 1] = xv
        end
    end
    return
end

@kernel function ssm_gates_batch_kernel!(beta_g, decay_g, beta_raw, alpha_raw, dt_bias, a, nv::Int, T::Int)
    g = Int(@index(Global)) - 1
    g < T * nv || return
    t = g ÷ nv
    i = g % nv
    off = t * nv + i
    @inbounds begin
        beta_g[off + 1] = 1.0f0 / (1.0f0 + exp(-beta_raw[off + 1]))
        x = alpha_raw[off + 1] + dt_bias[i + 1]
        sp = x > 20.0f0 ? x : log1p(exp(x))
        decay_g[off + 1] = exp(sp * a[i + 1])
    end
    return
end

@kernel function deltanet_update_batch_kernel!(o, s, beta_g, decay_g, y, nk::Int, nv::Int,
                                               dv::Int, dk::Int, k_interleave::Bool,
                                               scale::Float32, channels::Int, inner::Int, T::Int)
    gi = @index(Global, NTuple)
    vh = Int(gi[1]) - 1
    j = Int(gi[2]) - 1
    (vh >= nv || j >= dv) && return
    kh = k_interleave ? vh ÷ (nv ÷ nk) : vh % nk
    sm_off = (vh * dv + j) * dk
    @inbounds begin
        for t in 0:(T - 1)
            tb = t * nv + vh
            decay = decay_g[tb + 1]
            beta = beta_g[tb + 1]
            ybase = t * channels
            qoff = ybase + kh * dk
            koff = ybase + nk * dk + kh * dk
            voff = ybase + 2 * nk * dk + vh * dv
            for i in 0:(dk - 1)
                s[sm_off + i + 1] *= decay
            end
            sk = 0.0f0
            for i in 0:(dk - 1)
                sk += s[sm_off + i + 1] * y[koff + i + 1]
            end
            d = beta * (y[voff + j + 1] - sk)
            for i in 0:(dk - 1)
                s[sm_off + i + 1] += d * y[koff + i + 1]
            end
            acc = 0.0f0
            for i in 0:(dk - 1)
                acc += s[sm_off + i + 1] * y[qoff + i + 1]
            end
            o[t * inner + vh * dv + j + 1] = acc * scale
        end
    end
    return
end

@kernel function norm_gate_batch_kernel!(out, o, w, z, dv::Int, nv::Int, eps::Float32,
                                         sig::Bool, zrows::Int, T::Int, inner::Int)
    g = Int(@index(Global)) - 1
    g < T * nv || return
    t = g ÷ nv
    vh = g % nv
    off = t * inner + vh * dv
    s = 0.0f0
    @inbounds for i in 0:(dv - 1); s += o[off + i + 1]^2; end
    inv = 1.0f0 / sqrt(s / Float32(dv) + eps)
    @inbounds for i in 0:(dv - 1)
        v = o[off + i + 1] * inv * w[i + 1]
        gv = z[t * zrows + vh * dv + i + 1]
        gate = sig ? (1.0f0 / (1.0f0 + exp(-gv))) : (gv / (1.0f0 + exp(-gv)))
        out[off + i + 1] = v * gate
    end
    return
end

@kernel function norm_gate_kernel!(out, o, w, z, dv::Int, nv::Int, eps::Float32, sig::Bool,
                                   o_off::Int=0, z_off::Int=0, out_off::Int=0)
    vh = Int(@index(Global)) - 1
    vh < nv || return
    off = vh * dv
    s = 0.0f0
    @inbounds for i in 0:(dv - 1); s += o[o_off + off + i + 1]^2; end
    inv = 1.0f0 / sqrt(s / Float32(dv) + eps)
    @inbounds for i in 0:(dv - 1)
        v = o[o_off + off + i + 1] * inv * w[i + 1]
        g = z[z_off + off + i + 1]
        gate = sig ? (1.0f0 / (1.0f0 + exp(-g))) : (g / (1.0f0 + exp(-g)))
        out[out_off + off + i + 1] = v * gate
    end
    return
end

@kernel function ple_gate_kernel!(gated, key, query, value, n::Int, hc::Int)
    ch = Int(@index(Global)) - 1
    ch < hc || return
    off = ch * n
    s = 0.0f0
    @inbounds for i in 0:(n - 1); s += key[off + i + 1] * query[off + i + 1]; end
    s /= sqrt(Float32(n))
    sign = s > 0 ? 1.0f0 : (s < 0 ? -1.0f0 : 0.0f0)
    gate = 1.0f0 / (1.0f0 + exp(-(sign * sqrt(max(abs(s), 1.0f-6)))))
    @inbounds for i in 0:(n - 1); gated[off + i + 1] = value[i + 1] * gate; end
    return
end

@kernel function ple_conv_kernel!(r, gated, norm, kw, hist, d::Int, n::Int, hc::Int)
    i = Int(@index(Global)) - 1
    i < d || return
    ngram = 3
    @inbounds begin
        acc = kw[i * 4 + 4] * norm[i + 1]
        for k in 0:2
            acc += kw[i * 4 + k + 1] * hist[k * ngram * d + i + 1]
        end
        r[i + 1] += gated[i + 1] + acc / (1.0f0 + exp(-acc))
    end
    return
end

@kernel function ple_hist_update_kernel!(hist, norm, d::Int, nh::Int)
    i = Int(@index(Global)) - 1
    i < d || return
    @inbounds begin
        for k in 0:(nh - 2)
            hist[k * d + i + 1] = hist[(k + 1) * d + i + 1]
        end
        hist[(nh - 1) * d + i + 1] = norm[i + 1]
    end
    return
end

@kernel function deltanet_update_parallel_kernel!(o, s, beta_g, decay_g, y, nk::Int, nv::Int,
                                                   dv::Int, dk::Int, k_interleave::Bool,
                                                   scale::Float32, qkv_off::Int,
                                                   gate_off::Int=0, y_off::Int=0, o_off::Int=0)
    gid = Int(@index(Global, Linear)) - 1
    blk = gid ÷ 128
    tid = gid & 127
    vh = blk ÷ dv
    j = blk % dv
    red = @localmem Float32 (128,)
    if vh < nv && j < dv
        kh = k_interleave ? vh ÷ (nv ÷ nk) : vh % nk
        qoff = y_off + kh * dk
        koff = y_off + nk * dk + kh * dk
        voff = y_off + 2 * nk * dk + vh * dv
        sm_off = (vh * dv + j) * dk
        decay = decay_g[gate_off + vh + 1]
        beta = beta_g[gate_off + vh + 1]
        part = 0.0f0
        @inbounds for i in tid:128:(dk - 1)
            s[sm_off + i + 1] *= decay
            part += s[sm_off + i + 1] * y[koff + i + 1]
        end
        red[tid + 1] = part
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        d = beta * (y[voff + j + 1] - red[1])
        @synchronize()
        acc = 0.0f0
        @inbounds for i in tid:128:(dk - 1)
            s[sm_off + i + 1] += d * y[koff + i + 1]
            acc += s[sm_off + i + 1] * y[qoff + i + 1]
        end
        red[tid + 1] = acc
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        if tid == 0
            @inbounds o[o_off + vh * dv + j + 1] = red[1] * scale
        end
    end
    return
end

@kernel function ple_gate_parallel_kernel!(gated, key, query, value, n::Int, hc::Int)
    gid = Int(@index(Global, Linear)) - 1
    ch = gid ÷ 128
    tid = gid & 127
    red = @localmem Float32 (128,)
    if ch < hc
        off = ch * n
        s = 0.0f0
        @inbounds for i in tid:128:(n - 1)
            s += key[off + i + 1] * query[off + i + 1]
        end
        red[tid + 1] = s
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        ss = red[1] / sqrt(Float32(n))
        sign = ss > 0 ? 1.0f0 : (ss < 0 ? -1.0f0 : 0.0f0)
        gate = 1.0f0 / (1.0f0 + exp(-(sign * sqrt(max(abs(ss), 1.0f-6)))))
        @inbounds for i in tid:128:(n - 1)
            gated[off + i + 1] = value[i + 1] * gate
        end
    end
    return
end

@kernel function l2_norm_heads_parallel_kernel!(x, d::Int, nh::Int, eps::Float32, xoff::Int)
    gid = Int(@index(Global, Linear)) - 1
    r = gid ÷ 128
    tid = gid & 127
    red = @localmem Float32 (128,)
    if r < nh
        off = xoff + r * d
        s = 0.0f0
        @inbounds for i in tid:128:(d - 1)
            v = x[off + i + 1]
            s += v * v
        end
        red[tid + 1] = s
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        inv = 1.0f0 / max(sqrt(red[1]), eps)
        @inbounds for i in tid:128:(d - 1)
            x[off + i + 1] *= inv
        end
    end
    return
end

@kernel function norm_gate_parallel_kernel!(out, o, w, z, dv::Int, nv::Int, eps::Float32, sig::Bool,
                                            o_off::Int=0, z_off::Int=0, out_off::Int=0)
    gid = Int(@index(Global, Linear)) - 1
    vh = gid ÷ 128
    tid = gid & 127
    red = @localmem Float32 (128,)
    if vh < nv
        off = vh * dv
        s = 0.0f0
        @inbounds for i in tid:128:(dv - 1)
            v = o[o_off + off + i + 1]
            s += v * v
        end
        red[tid + 1] = s
        @synchronize()
        for step in (64, 32, 16, 8, 4, 2, 1)
            if tid < step
                red[tid + 1] += red[tid + step + 1]
            end
            @synchronize()
        end
        inv = 1.0f0 / sqrt(red[1] / Float32(dv) + eps)
        @inbounds for i in tid:128:(dv - 1)
            v = o[o_off + off + i + 1] * inv * w[i + 1]
            gv = z[z_off + off + i + 1]
            gate = sig ? (1.0f0 / (1.0f0 + exp(-gv))) : (gv / (1.0f0 + exp(-gv)))
            out[out_off + off + i + 1] = v * gate
        end
    end
    return
end

# --- quantized KV helpers ---
@inline function kv_rowbytes(mode::Int, hd::Int)
    if mode == 0
        return 4 * hd
    elseif mode == 1
        return 2 * hd
    elseif mode == 2 # q8
        return hd + hd ÷ 16
    elseif mode == 3 # q4
        return hd ÷ 2 + hd ÷ 16
    elseif mode == 4 # q5
        return (hd ÷ 32) * 22
    elseif mode == 5 # q2
        return 3 * hd ÷ 8
    else
        return 2 * hd
    end
end

@inline function read_u16(src, o::Int)
    UInt16(src[o + 1]) | (UInt16(src[o + 2]) << 8)
end
@inline function read_u32(src, o::Int)
    UInt32(src[o + 1]) | (UInt32(src[o + 2]) << 8) | (UInt32(src[o + 3]) << 16) | (UInt32(src[o + 4]) << 24)
end
@inline function write_u16!(dst, o::Int, v::UInt16)
    dst[o + 1] = UInt8(v & 0xff)
    dst[o + 2] = UInt8(v >> 8)
end
@inline function write_u32!(dst, o::Int, v::UInt32)
    dst[o + 1] = UInt8(v & 0xff)
    dst[o + 2] = UInt8((v >> 8) & 0xff)
    dst[o + 3] = UInt8((v >> 16) & 0xff)
    dst[o + 4] = UInt8((v >> 24) & 0xff)
end
@inline function kv_load(src, headrow::Int, w::Int, hd::Int, mode::Int)
    rb = kv_rowbytes(mode, hd)
    ro = headrow * rb
    if mode == 0
        v = reinterpret(Float32, read_u32(src, ro + 4 * w))
        return v
    elseif mode == 1
        return Float32(reinterpret(Float16, read_u16(src, ro + 2 * w)))
    elseif mode == 2
        d = Float32(reinterpret(Float16, read_u16(src, ro + hd + 2 * (w ÷ 32))))
        q = reinterpret(Int8, src[ro + w + 1])
        return Float32(q) * d
    elseif mode == 3
        b = src[ro + (w ÷ 2) + 1]
        nib = (w & 1) == 0 ? (b & 0x0f) : (b >> 4)
        d = Float32(reinterpret(Float16, read_u16(src, ro + hd ÷ 2 + 2 * (w ÷ 32))))
        return Float32(Int(nib) - 8) * d
    elseif mode == 4
        blk = w ÷ 32; bp = w & 31; j = bp & 15
        bo = ro + blk * 22
        d = Float32(reinterpret(Float16, read_u16(src, bo)))
        qh = read_u32(src, bo + 2)
        bb = src[bo + 6 + j + 1]
        clow = bp < 16 ? (bb & 0x0f) : (bb >> 4)
        code = Int(clow) | (Int((qh >> bp) & 1) << 4)
        return Float32(code - 16) * d
    elseif mode == 5
        b = src[ro + (w ÷ 4) + 1]
        code = Int((b >> (2 * (w & 3))) & 3)
        d = Float32(reinterpret(Float16, read_u16(src, ro + hd ÷ 4 + 2 * (w ÷ 32))))
        mn = Float32(reinterpret(Float16, read_u16(src, ro + hd ÷ 4 + hd ÷ 16 + 2 * (w ÷ 32))))
        return Float32(code) * d + mn
    else
        return 0.0f0
    end
end

@kernel function kv_write_float_kernel!(kc, vc, k, v, pos::Int, nkv::Int, hd::Int, mode_k::Int, mode_v::Int)
    idx = Int(@index(Global)) - 1
    (idx >= nkv * hd) && return
    head = idx ÷ hd; w = idx % hd
    krb = kv_rowbytes(mode_k, hd); vrb = kv_rowbytes(mode_v, hd)
    krow = pos * nkv + head; vrow = pos * nkv + head
    x = k[idx + 1]
    @inbounds if mode_k == 0
        write_u32!(kc, krow * krb + 4 * w, reinterpret(UInt32, x))
    else
        write_u16!(kc, krow * krb + 2 * w, reinterpret(UInt16, Float16(x)))
    end
    y = v[idx + 1]
    @inbounds if mode_v == 0
        write_u32!(vc, vrow * vrb + 4 * w, reinterpret(UInt32, y))
    else
        write_u16!(vc, vrow * vrb + 2 * w, reinterpret(UInt16, Float16(y)))
    end
    return
end

@kernel function kv_write_float_one_kernel!(cache, x, pos::Int, nkv::Int, hd::Int, mode::Int, x_off::Int=0)
    idx = Int(@index(Global)) - 1
    (idx >= nkv * hd) && return
    head = idx ÷ hd; w = idx % hd
    rb = kv_rowbytes(mode, hd)
    ro = (pos * nkv + head) * rb
    @inbounds if mode == 0
        write_u32!(cache, ro + 4 * w, reinterpret(UInt32, x[x_off + idx + 1]))
    else
        write_u16!(cache, ro + 2 * w, reinterpret(UInt16, Float16(x[x_off + idx + 1])))
    end
    return
end

@kernel function kv_write_q8_kernel!(cache, x, pos::Int, nkv::Int, hd::Int, nblocks_total::Int, x_off::Int=0)
    blk = Int(@index(Global)) - 1
    blk < nblocks_total || return
    headrow = blk # (pos*nkv + head)*blocks; handled below via idx
    head = blk % nkv
    bidx = blk ÷ nkv
    base = x_off + head * hd
    @inbounds begin
        mx = 0.0f0
        for j in 0:31
            v = abs(x[base + bidx * 32 + j + 1])
            mx = max(mx, v)
        end
        d = mx / 127.0f0
        rb = hd + hd ÷ 16
        ro = (pos * nkv + head) * rb + bidx * 32
        for j in 0:31
            xv = x[base + bidx * 32 + j + 1]
            q = d == 0.0f0 ? 0.0f0 : round(xv / d)
            q = clamp(q, -127.0f0, 127.0f0)
            cache[ro + j + 1] = reinterpret(UInt8, Int8(Int(q)))
        end
        write_u16!(cache, (pos * nkv + head) * rb + hd + 2 * bidx, reinterpret(UInt16, Float16(d)))
    end
    return
end

@kernel function kv_write_q4_kernel!(cache, x, pos::Int, nkv::Int, hd::Int, nblocks_total::Int, x_off::Int=0)
    blk = Int(@index(Global)) - 1
    blk < nblocks_total || return
    head = blk % nkv; bidx = blk ÷ nkv
    base = x_off + head * hd
    rb = hd ÷ 2 + hd ÷ 16
    ro = (pos * nkv + head) * rb + bidx * 16
    @inbounds begin
        mx = 0.0f0
        for j in 0:31
            v = abs(x[base + bidx * 32 + j + 1])
            mx = max(mx, v)
        end
        d = mx / 7.0f0
        for j in 0:15
            x0 = x[base + bidx * 32 + 2 * j + 1]
            x1 = x[base + bidx * 32 + 2 * j + 2]
            q0 = d == 0.0f0 ? 0.0f0 : round(x0 / d)
            q1 = d == 0.0f0 ? 0.0f0 : round(x1 / d)
            q0 = clamp(q0, -7.0f0, 7.0f0); q1 = clamp(q1, -7.0f0, 7.0f0)
            nib0 = Int(q0) + 8; nib1 = Int(q1) + 8
            cache[ro + j + 1] = UInt8((nib0 & 0x0f) | ((nib1 & 0x0f) << 4))
        end
        write_u16!(cache, (pos * nkv + head) * rb + hd ÷ 2 + 2 * bidx, reinterpret(UInt16, Float16(d)))
    end
    return
end

@kernel function kv_write_q5_kernel!(cache, x, pos::Int, nkv::Int, hd::Int, nblocks_total::Int, x_off::Int=0)
    blk = Int(@index(Global)) - 1
    blk < nblocks_total || return
    head = blk % nkv; bidx = blk ÷ nkv
    base = x_off + head * hd
    rb = (hd ÷ 32) * 22
    bo = (pos * nkv + head) * rb + bidx * 22
    @inbounds begin
        mx = 0.0f0
        for j in 0:31
            mx = max(mx, abs(x[base + bidx * 32 + j + 1]))
        end
        d = mx / 16.0f0
        qh = UInt32(0)
        for j in 0:31
            xv = x[base + bidx * 32 + j + 1]
            q = d == 0.0f0 ? 16.0f0 : round(xv / d + 16.0f0)
            q = clamp(q, 0.0f0, 31.0f0)
            qi = Int(q)
            ((qi >> 4) & 1) != 0 && (qh |= UInt32(1) << j)
        end
        write_u16!(cache, bo, reinterpret(UInt16, Float16(d)))
        write_u32!(cache, bo + 2, qh)
        for j in 0:15
            x0 = x[base + bidx * 32 + j + 1]; x1 = x[base + bidx * 32 + j + 16 + 1]
            q0 = d == 0.0f0 ? 16 : clamp(Int(round(x0 / d + 16.0f0)), 0, 31)
            q1 = d == 0.0f0 ? 16 : clamp(Int(round(x1 / d + 16.0f0)), 0, 31)
            cache[bo + 6 + j + 1] = UInt8((q0 & 0x0f) | ((q1 & 0x0f) << 4))
        end
    end
    return
end

@kernel function kv_write_q2_kernel!(cache, x, pos::Int, nkv::Int, hd::Int, nblocks_total::Int, x_off::Int=0)
    blk = Int(@index(Global)) - 1
    blk < nblocks_total || return
    head = blk % nkv; bidx = blk ÷ nkv
    base = x_off + head * hd
    rb = 3 * hd ÷ 8
    ro = (pos * nkv + head) * rb
    @inbounds begin
        mx = -1.0f30; mn = 1.0f30
        for j in 0:31
            xv = x[base + bidx * 32 + j + 1]
            mx = max(mx, xv); mn = min(mn, xv)
        end
        dr = max(0.0f0, mx - mn) / 3.0f0
        for j in 0:7
            byte = UInt8(0)
            for k in 0:3
                idx = j * 4 + k
                xv = x[base + bidx * 32 + idx + 1]
                q = dr == 0.0f0 ? 0.0f0 : round((xv - mn) / dr)
                qi = clamp(Int(q), 0, 3)
                byte |= UInt8((qi & 3) << (2 * k))
            end
            cache[ro + bidx * 8 + j + 1] = byte
        end
        write_u16!(cache, ro + hd ÷ 4 + 2 * bidx, reinterpret(UInt16, Float16(dr)))
        write_u16!(cache, ro + hd ÷ 4 + hd ÷ 16 + 2 * bidx, reinterpret(UInt16, Float16(mn)))
    end
    return
end

@kernel function rope_heads_mrope_pos_kernel!(x, hd::Int, nheads::Int, nrot::Int, base::Float32,
                                              posbuf, posoff::Int, s0::Int, s1::Int, s2::Int, s3::Int)
    gi = @index(Global, NTuple)
    h = Int(gi[1]) - 1
    i = Int(gi[2]) - 1
    (h >= nheads || i >= nrot ÷ 2) && return
    p0 = Int(posbuf[1]) + posoff
    period = s0 + s1 + s2 + s3
    j = period == 0 ? i : i % period
    theta = Float64(p0) * (Float64(base) ^ (-2.0 * i / nrot))
    sn = Float32(sin(theta)); c = Float32(cos(theta))
    half = nrot >> 1
    off = h * hd
    @inbounds begin
        a = x[off + i + 1]; b = x[off + i + half + 1]
        x[off + i + 1] = a * c - b * sn
        x[off + i + half + 1] = a * sn + b * c
    end
    return
end

@kernel function rope_heads_pos_kernel!(x, hd::Int, nheads::Int, nrot::Int, base::Float32,
                                       posbuf, posoff::Int, dim_off::Int)
    gi = @index(Global, NTuple)
    h = Int(gi[1]) - 1
    i = Int(gi[2]) - 1
    (h >= nheads || i >= nrot ÷ 2) && return
    p0 = Int(posbuf[1]) + posoff
    theta = Float64(p0) * (Float64(base) ^ (-2.0 * i / nrot))
    sn = Float32(sin(theta)); c = Float32(cos(theta))
    half = nrot >> 1
    off = h * hd + dim_off
    @inbounds begin
        a = x[off + i + 1]; b = x[off + i + half + 1]
        x[off + i + 1] = a * c - b * sn
        x[off + i + half + 1] = a * sn + b * c
    end
    return
end

@kernel function kv_write_float_one_pos_kernel!(cache, x, posbuf, posoff::Int, nkv::Int, hd::Int, mode::Int, x_off::Int=0)
    idx = Int(@index(Global)) - 1
    (idx >= nkv * hd) && return
    head = idx ÷ hd; w = idx % hd
    pos = Int(posbuf[1]) + posoff
    rb = kv_rowbytes(mode, hd)
    ro = (pos * nkv + head) * rb
    @inbounds if mode == 0
        write_u32!(cache, ro + 4 * w, reinterpret(UInt32, x[x_off + idx + 1]))
    else
        write_u16!(cache, ro + 2 * w, reinterpret(UInt16, Float16(x[x_off + idx + 1])))
    end
    return
end

@kernel function kv_write_q8_pos_kernel!(cache, x, posbuf, posoff::Int, nkv::Int, hd::Int, nblocks_total::Int, x_off::Int=0)
    blk = Int(@index(Global)) - 1
    blk < nblocks_total || return
    head = blk % nkv
    bidx = blk ÷ nkv
    pos = Int(posbuf[1]) + posoff
    base = x_off + head * hd
    @inbounds begin
        mx = 0.0f0
        for j in 0:31
            mx = max(mx, abs(x[base + bidx * 32 + j + 1]))
        end
        d = mx / 127.0f0
        rb = hd + hd ÷ 16
        ro = (pos * nkv + head) * rb + bidx * 32
        for j in 0:31
            xv = x[base + bidx * 32 + j + 1]
            q = d == 0.0f0 ? 0.0f0 : round(xv / d)
            q = clamp(q, -127.0f0, 127.0f0)
            cache[ro + j + 1] = reinterpret(UInt8, Int8(Int(q)))
        end
        write_u16!(cache, (pos * nkv + head) * rb + hd + 2 * bidx, reinterpret(UInt16, Float16(d)))
    end
    return
end

@kernel function kv_write_q4_pos_kernel!(cache, x, posbuf, posoff::Int, nkv::Int, hd::Int, nblocks_total::Int, x_off::Int=0)
    blk = Int(@index(Global)) - 1
    blk < nblocks_total || return
    head = blk % nkv; bidx = blk ÷ nkv
    pos = Int(posbuf[1]) + posoff
    base = x_off + head * hd
    rb = hd ÷ 2 + hd ÷ 16
    ro = (pos * nkv + head) * rb + bidx * 16
    @inbounds begin
        mx = 0.0f0
        for j in 0:31
            mx = max(mx, abs(x[base + bidx * 32 + j + 1]))
        end
        d = mx / 7.0f0
        for j in 0:15
            x0 = x[base + bidx * 32 + 2 * j + 1]
            x1 = x[base + bidx * 32 + 2 * j + 2]
            q0 = d == 0.0f0 ? 0.0f0 : round(x0 / d)
            q1 = d == 0.0f0 ? 0.0f0 : round(x1 / d)
            q0 = clamp(q0, -7.0f0, 7.0f0); q1 = clamp(q1, -7.0f0, 7.0f0)
            nib0 = Int(q0) + 8; nib1 = Int(q1) + 8
            cache[ro + j + 1] = UInt8((nib0 & 0x0f) | ((nib1 & 0x0f) << 4))
        end
        write_u16!(cache, (pos * nkv + head) * rb + hd ÷ 2 + 2 * bidx, reinterpret(UInt16, Float16(d)))
    end
    return
end

@kernel function qsa_pool_add_pos_kernel!(pool, raw, posbuf, posoff::Int, d::Int, raw_off::Int=0)
    i = Int(@index(Global)) - 1
    i < d || return
    pos = Int(posbuf[1]) + posoff
    block = pos ÷ 4
    off = block * d + i
    @inbounds if (pos % 4) == 0
        pool[off + 1] = raw[raw_off + i + 1] / 4.0f0
    else
        pool[off + 1] += raw[raw_off + i + 1] / 4.0f0
    end
    return
end

@kernel function qsa_finish_pos_kernel!(pool, posbuf, posoff::Int, d::Int, nrot::Int,
                                        base::Float32, eps::Float32, normw)
    pos = Int(posbuf[1]) + posoff
    block_start_pos = pos + 1 - 4
    block = block_start_pos ÷ 4
    off = block * d
    s = 0.0f0
    @inbounds for i in 0:(d - 1)
        s += pool[off + i + 1]^2
    end
    sc = 1.0f0 / sqrt(s / Float32(d) + eps)
    @inbounds for i in 0:(d - 1)
        pool[off + i + 1] = pool[off + i + 1] * sc * normw[i + 1]
    end
    half = nrot ÷ 2
    @inbounds for i in 0:(min(half, d) - 1)
        theta = Float64(block_start_pos) * (Float64(base) ^ (-2.0 * i / nrot))
        sn = Float32(sin(theta)); c = Float32(cos(theta))
        a = pool[off + i + 1]; b = pool[off + i + half + 1]
        pool[off + i + 1] = a * c - b * sn
        pool[off + i + half + 1] = a * sn + b * c
    end
    return
end

@kernel function attention_decode_block_pos_kernel!(out, q, kc, vc, cells, posbuf, posoff::Int,
                                                     nh::Int, nkv::Int, hd::Int, scale::Float32,
                                                     window::Int, ::Val{MK}, ::Val{MV}, ::Val{B},
                                                     sink, has_sink::Bool, qg, has_gate::Bool,
                                                     qg_off::Int=0, out_off::Int=0) where {MK,MV,B}
    gid = Int(@index(Global)) - 1
    head = gid ÷ 256
    lane = gid & 255
    red = @localmem Float32 (8,)
    head < nh || return
    ncells = Int(posbuf[1]) + posoff + 1
    g = head ÷ (nh ÷ nkv)
    active = lane < hd
    qoff = head * hd
    qj = active ? q[qoff + lane + 1] : 0.0f0
    m = has_sink ? sink[head + 1] : -1.0f30
    den = has_sink ? 1.0f0 : 0.0f0
    outj = 0.0f0
    warp = lane >> 5
    lw = lane & 31
    for ci in 1:ncells
        t = cells[ci]
        slot = window > 0 ? mod(t, window) : t
        hrow = slot * nkv + g
        kj = active ? kv_load(kc, hrow, lane, hd, MK) : 0.0f0
        val = qj * kj
        val += device_shfl_down(Val(B), val, 16)
        val += device_shfl_down(Val(B), val, 8)
        val += device_shfl_down(Val(B), val, 4)
        val += device_shfl_down(Val(B), val, 2)
        val += device_shfl_down(Val(B), val, 1)
        if lw == 0
            red[warp + 1] = val
        end
        @synchronize()
        v = lane < 8 ? red[lane + 1] : 0.0f0
        v += device_shfl_down(Val(B), v, 4)
        v += device_shfl_down(Val(B), v, 2)
        v += device_shfl_down(Val(B), v, 1)
        if lane == 0
            red[1] = v
        end
        @synchronize()
        score = red[1] * scale
        @synchronize()
        if active
            mnew = max(m, score)
            alpha = m > -1.0f29 ? exp(m - mnew) : 0.0f0
            w = exp(score - mnew)
            m = mnew
            den = den * alpha + w
            vj = kv_load(vc, hrow, lane, hd, MV)
            outj = outj * alpha + w * vj
        end
    end
    if active
        o = outj / den
        if has_gate
            gqoff = qg_off + head * (2 * hd) + hd
            o *= 1.0f0 / (1.0f0 + exp(-qg[gqoff + lane + 1]))
        end
        out[out_off + qoff + lane + 1] = o
    end
    return
end

# Device-side router routing (softmax/sigmoid + top-k), one workgroup per token.
@kernel function moe_flag_inc_kernel!(flag)
    i = Int(@index(Global))
    if i == 1
        @inbounds flag[1] = flag[1] + 1
    end
    return
end

@kernel function moe_wait_done_kernel!(rf, df, maxit::Int)
    i = Int(@index(Global))
    if i == 1
        it = 0
        @inbounds while it < maxit
            r = rf[1]
            d = df[1]
            d >= r && break
            it += 1
        end
    end
    return
end

@kernel function moe_cpu_add_kernel!(y, cy, n::Int, T::Int)
    i = Int(@index(Global)) - 1
    if i < n * T
        @inbounds y[i + 1] += cy[i + 1]
    end
    return
end

@kernel function moe_route_topk_kernel!(ids, wts, logits, n_exp::Int, k::Int, T::Int,
                                        sigmoid::Bool, escale::Float32)
    gid = Int(@index(Global, Linear)) - 1
    t = gid ÷ 256
    tid = gid & 255
    vals = @localmem Float32 (256,)
    idxs = @localmem Int32 (256,)
    if t < T
        x = tid < n_exp ? logits[t * n_exp + tid + 1] : -1.0f30
        pv = 0.0f0
        if sigmoid
            pv = tid < n_exp ? 1.0f0 / (1.0f0 + exp(-x)) : 0.0f0
        else
            vals[tid + 1] = x
            for step in (128, 64, 32, 16, 8, 4, 2, 1)
                if tid < step
                    vals[tid + 1] = max(vals[tid + 1], vals[tid + step + 1])
                end
                @synchronize()
            end
            mx = vals[1]
            @synchronize()
            pv = tid < n_exp ? exp(x - mx) : 0.0f0
            vals[tid + 1] = pv
            @synchronize()
            for step in (128, 64, 32, 16, 8, 4, 2, 1)
                if tid < step
                    vals[tid + 1] += vals[tid + step + 1]
                end
                @synchronize()
            end
            sm = vals[1]
            @synchronize()
            pv = sm > 0.0f0 ? pv / sm : 0.0f0
        end
        sump = 0.0f0
        for j in 0:(k - 1)
            vals[tid + 1] = pv
            idxs[tid + 1] = Int32(tid)
            @synchronize()
            for step in (128, 64, 32, 16, 8, 4, 2, 1)
                if tid < step
                    v1 = vals[tid + 1]; i1 = idxs[tid + 1]
                    v2 = vals[tid + step + 1]; i2 = idxs[tid + step + 1]
                    if v2 > v1 || (v2 == v1 && i2 < i1)
                        vals[tid + 1] = v2
                        idxs[tid + 1] = i2
                    end
                end
                @synchronize()
            end
            best = Int(idxs[1])
            bestv = vals[1]
            if tid == 0
                @inbounds ids[t * k + j + 1] = Int32(best)
                @inbounds wts[t * k + j + 1] = bestv
                sump += bestv
            end
            if tid == best
                pv = -1.0f30
            end
            @synchronize()
        end
        if tid == 0
            sc = 1.0f0 / max(sump, 6.103515625f-5) * (escale == 0.0f0 ? 1.0f0 : escale)
            for j in 0:(k - 1)
                @inbounds wts[t * k + j + 1] *= sc
            end
        end
    end
    return
end

# Dense causal attention prefill for a chunk of T query tokens. One workgroup
# (256 threads) per (head, token); threads own head_dim outputs and cooperatively
# reduce each key's query-key dot product with warp shuffles.
@kernel function attention_prefill_dense_kernel!(out, q, kc, vc, qraw, pos0::Int, T::Int,
                                                 nh::Int, nkv::Int, hd::Int, scale::Float32,
                                                 ::Val{MK}, ::Val{MV}, ::Val{B},
                                                 sink, has_sink::Bool, has_gate::Bool) where {MK,MV,B}
    gid = Int(@index(Global)) - 1
    pair = gid ÷ 256
    lane = gid & 255
    npairs = T * nh
    red = @localmem Float32 (8,)
    pair < npairs || return
    head = pair % nh
    t = pair ÷ nh
    g = head ÷ (nh ÷ nkv)
    active = lane < hd
    qoff = t * (nh * hd) + head * hd + lane
    qj = active ? q[qoff + 1] : 0.0f0
    nkeys = pos0 + t + 1
    m = has_sink ? sink[head + 1] : -1.0f30
    den = has_sink ? 1.0f0 : 0.0f0
    outj = 0.0f0
    warp = lane >> 5
    lw = lane & 31
    for k in 0:(nkeys - 1)
        hrow = k * nkv + g
        kj = active ? kv_load(kc, hrow, lane, hd, MK) : 0.0f0
        val = qj * kj
        val += device_shfl_down(Val(B), val, 16)
        val += device_shfl_down(Val(B), val, 8)
        val += device_shfl_down(Val(B), val, 4)
        val += device_shfl_down(Val(B), val, 2)
        val += device_shfl_down(Val(B), val, 1)
        if lw == 0
            red[warp + 1] = val
        end
        @synchronize()
        v = lane < 8 ? red[lane + 1] : 0.0f0
        v += device_shfl_down(Val(B), v, 4)
        v += device_shfl_down(Val(B), v, 2)
        v += device_shfl_down(Val(B), v, 1)
        if lane == 0
            red[1] = v
        end
        @synchronize()
        score = red[1] * scale
        @synchronize()
        if active
            mnew = max(m, score)
            alpha = m > -1.0f29 ? exp(m - mnew) : 0.0f0
            w = exp(score - mnew)
            m = mnew
            den = den * alpha + w
            vj = kv_load(vc, hrow, lane, hd, MV)
            outj = outj * alpha + w * vj
        end
    end
    if active
        o = outj / den
        if has_gate
            qgoff = t * (2 * hd * nh) + head * (2 * hd) + hd + lane
            o *= 1.0f0 / (1.0f0 + exp(-qraw[qgoff + 1]))
        end
        out[qoff + 1] = o
    end
    return
end

@kernel function ple_gate_batch_kernel!(gated, key, query, value, n::Int, hc::Int, T::Int)
    g = Int(@index(Global)) - 1
    g < hc * T || return
    t = g ÷ hc
    ch = g % hc
    off = g * n
    voff = t * n
    s = 0.0f0
    @inbounds for i in 0:(n - 1)
        s += key[off + i + 1] * query[off + i + 1]
    end
    s /= sqrt(Float32(n))
    sign = s > 0 ? 1.0f0 : (s < 0 ? -1.0f0 : 0.0f0)
    gate = 1.0f0 / (1.0f0 + exp(-(sign * sqrt(max(abs(s), 1.0f-6)))))
    @inbounds for i in 0:(n - 1)
        gated[off + i + 1] = value[voff + i + 1] * gate
    end
    return
end

@kernel function ple_conv_batch_kernel!(r, gated, norm, kw, hist, d::Int, n::Int, T::Int)
    i = Int(@index(Global)) - 1
    i < d || return
    @inbounds begin
        h0 = hist[i + 1]
        h1 = hist[d + i + 1]
        h2 = hist[2 * d + i + 1]
        h3 = hist[3 * d + i + 1]
        h4 = hist[4 * d + i + 1]
        h5 = hist[5 * d + i + 1]
        h6 = hist[6 * d + i + 1]
        h7 = hist[7 * d + i + 1]
        h8 = hist[8 * d + i + 1]
        for t in 0:(T - 1)
            off = t * d + i + 1
            nv = norm[off]
            acc = kw[i * 4 + 4] * nv + kw[i * 4 + 1] * h0 + kw[i * 4 + 2] * h3 + kw[i * 4 + 3] * h6
            r[off] += gated[off] + acc / (1.0f0 + exp(-acc))
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = nv
        end
        hist[i + 1] = h0
        hist[d + i + 1] = h1
        hist[2 * d + i + 1] = h2
        hist[3 * d + i + 1] = h3
        hist[4 * d + i + 1] = h4
        hist[5 * d + i + 1] = h5
        hist[6 * d + i + 1] = h6
        hist[7 * d + i + 1] = h7
        hist[8 * d + i + 1] = h8
    end
    return
end

@kernel function attention_decode_block_kernel!(out, q, kc, vc, cells, ncells::Int,
                                                 nh::Int, nkv::Int, hd::Int, scale::Float32,
                                                 window::Int, ::Val{MK}, ::Val{MV}, ::Val{B},
                                                 sink, has_sink::Bool, qg, has_gate::Bool,
                                                 qg_off::Int=0, out_off::Int=0) where {MK,MV,B}
    gid = Int(@index(Global)) - 1
    head = gid ÷ 256
    lane = gid & 255
    red = @localmem Float32 (8,)
    head < nh || return
    g = head ÷ (nh ÷ nkv)
    active = lane < hd
    qoff = head * hd
    qj = active ? q[qoff + lane + 1] : 0.0f0
    m = has_sink ? sink[head + 1] : -1.0f30
    den = has_sink ? 1.0f0 : 0.0f0
    outj = 0.0f0
    warp = lane >> 5
    lw = lane & 31
    for ci in 1:ncells
        t = cells[ci]
        slot = window > 0 ? mod(t, window) : t
        hrow = slot * nkv + g
        kj = active ? kv_load(kc, hrow, lane, hd, MK) : 0.0f0
        val = qj * kj
        val += device_shfl_down(Val(B), val, 16)
        val += device_shfl_down(Val(B), val, 8)
        val += device_shfl_down(Val(B), val, 4)
        val += device_shfl_down(Val(B), val, 2)
        val += device_shfl_down(Val(B), val, 1)
        if lw == 0
            red[warp + 1] = val
        end
        @synchronize()
        v = lane < 8 ? red[lane + 1] : 0.0f0
        v += device_shfl_down(Val(B), v, 4)
        v += device_shfl_down(Val(B), v, 2)
        v += device_shfl_down(Val(B), v, 1)
        if lane == 0
            red[1] = v
        end
        @synchronize()
        score = red[1] * scale
        @synchronize()
        if active
            mnew = max(m, score)
            alpha = m > -1.0f29 ? exp(m - mnew) : 0.0f0
            w = exp(score - mnew)
            m = mnew
            den = den * alpha + w
            vj = kv_load(vc, hrow, lane, hd, MV)
            outj = outj * alpha + w * vj
        end
    end
    if active
        o = outj / den
        if has_gate
            gqoff = qg_off + head * (2 * hd) + hd
            o *= 1.0f0 / (1.0f0 + exp(-qg[gqoff + lane + 1]))
        end
        out[out_off + qoff + lane + 1] = o
    end
    return
end

@kernel function attention_decode_kernel!(out, q, kc, vc, cells, ncells::Int, nh::Int, nkv::Int, hd::Int,
                                         scale::Float32, window::Int, ::Val{MK}, ::Val{MV},
                                         sink, has_sink::Bool, qg, has_gate::Bool,
                                         qg_off::Int=0, out_off::Int=0) where {MK, MV}
    head = Int(@index(Global)) - 1
    head < nh || return
    g = head ÷ (nh ÷ nkv)
    qoff = head * hd
    gqoff = qg_off + head * (has_gate ? 2 * hd : hd) + hd
    @inbounds begin
        m = has_sink ? sink[head + 1] : -1.0f30
        for ci in 1:ncells
            t = cells[ci]
            slot = window > 0 ? mod(t, window) : t
            hrow = slot * nkv + g
            dot = 0.0f0
            for j in 0:(hd - 1)
                dot += q[qoff + j + 1] * kv_load(kc, hrow, j, hd, MK)
            end
            m = max(m, dot * scale)
        end
        den = has_sink ? exp(sink[head + 1] - m) : 0.0f0
        for ci in 1:ncells
            t = cells[ci]
            slot = window > 0 ? mod(t, window) : t
            hrow = slot * nkv + g
            dot = 0.0f0
            for j in 0:(hd - 1)
                dot += q[qoff + j + 1] * kv_load(kc, hrow, j, hd, MK)
            end
            den += exp(dot * scale - m)
        end
        inv = 1.0f0 / den
        for j in 0:(hd - 1)
            out[out_off + qoff + j + 1] = 0.0f0
        end
        for ci in 1:ncells
            t = cells[ci]
            slot = window > 0 ? mod(t, window) : t
            hrow = slot * nkv + g
            dot = 0.0f0
            for j in 0:(hd - 1)
                dot += q[qoff + j + 1] * kv_load(kc, hrow, j, hd, MK)
            end
            w = exp(dot * scale - m) * inv
            for j in 0:(hd - 1)
                out[out_off + qoff + j + 1] += w * kv_load(vc, hrow, j, hd, MV)
            end
        end
        if has_gate
            for j in 0:(hd - 1)
                out[out_off + qoff + j + 1] *= 1.0f0 / (1.0f0 + exp(-qg[gqoff + j + 1]))
            end
        end
    end
    return
end

@kernel function qsa_pool_add_kernel!(pool, raw, pos::Int, d::Int, raw_off::Int=0)
    i = Int(@index(Global)) - 1
    i < d || return
    block = pos ÷ 4
    off = block * d + i
    @inbounds if (pos % 4) == 0
        pool[off + 1] = raw[raw_off + i + 1] / 4.0f0
    else
        pool[off + 1] += raw[raw_off + i + 1] / 4.0f0
    end
    return
end

@kernel function qsa_finish_kernel!(pool, block_start_pos::Int, d::Int, nrot::Int, base::Float32, eps::Float32, normw)
    # one thread handles the whole block mean (d=128) then its rope
    block = block_start_pos ÷ 4
    off = block * d
    s = 0.0f0
    @inbounds for i in 0:(d - 1)
        s += pool[off + i + 1]^2
    end
    sc = 1.0f0 / sqrt(s / Float32(d) + eps)
    @inbounds for i in 0:(d - 1)
        pool[off + i + 1] = pool[off + i + 1] * sc * normw[i + 1]
    end
    half = nrot ÷ 2
    @inbounds for i in 0:(min(half, d) - 1)
        theta = Float64(block_start_pos) * (Float64(base) ^ (-2.0 * i / nrot))
        sn = Float32(sin(theta)); c = Float32(cos(theta))
        a = pool[off + i + 1]; b = pool[off + i + half + 1]
        pool[off + i + 1] = a * c - b * sn
        pool[off + i + half + 1] = a * sn + b * c
    end
    return
end

@kernel function qsa_score_kernel!(score, q, pool, nh::Int, d::Int, nb::Int)
    b = Int(@index(Global)) - 1
    b < nb || return
    s = 0.0f0
    koff = b * d
    @inbounds for h in 0:(nh - 1)
        qoff = h * d
        dot = 0.0f0
        for j in 0:(d - 1)
            dot += q[qoff + j + 1] * pool[koff + j + 1]
        end
        dot > 0 && (s += dot)
    end
    @inbounds score[b + 1] = s / sqrt(Float32(d))
    return
end


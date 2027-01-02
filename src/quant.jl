# GGML block layouts and scalar reference dequantization.
# Ported from reference/RustingStrata/src/quant/mod.rs (itself from llama.cpp ggml-quants.c, MIT).

include("quant_tables.jl")

@enum GgmlType::Int32 begin
    F32 = 0
    F16 = 1
    BF16 = 30
    F8E4M3 = 43
    Q1_0 = 41
    Q2_0 = 42
    PQ2_0 = 142
    TQ1_0 = 34
    TQ2_0 = 35
    PTQ1_0 = 143
    TQ2T = 144
    TQK6 = 145
    TQK7 = 146
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q8K = 15
    Q2K = 10
    Q3K = 11
    Q4K = 12
    Q5K = 13
    Q6K = 14
    IQ1S = 19
    IQ1M = 29
    IQ2XXS = 16
    IQ2XS = 17
    IQ2S = 22
    IQ3XXS = 18
    IQ3S = 21
    IQ4XS = 23
    IQ4NL = 20
    MXFP4 = 39
    NVFP4 = 40
    MXFP8 = 141
end

# Note: PTQ1R and TQ2T both use the in-memory / on-disk id 144 in the Rust enum; we
# keep TQ2T as the file type id and treat PTQ1R as a separate symbol alias below.
const PTQ1_0R = TQ2T
const PTQ1R = TQ2T

function ggmltype(id::Integer)
    id == 143 && return PTQ1_0
    id == 144 && return TQ2T
    for t in instances(GgmlType)
        Int(t) == id && return t
    end
    throw(ArgumentError("unsupported quant type id $id"))
end

ggmltype_name(t::GgmlType) = string(t)

function block_elems(t::GgmlType)
    if t in (F32, F16, BF16, F8E4M3)
        1
    elseif t in (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, IQ4NL, MXFP4, MXFP8)
        32
    elseif t in (Q2_0, NVFP4)
        64
    elseif t in (Q1_0, PQ2_0, PTQ1_0, PTQ1_0R, TQ2T, TQK6, TQK7)
        128
    else
        256
    end
end

function block_bytes(t::GgmlType)
    t == F32 && return 4
    t == F16 && return 2
    t == BF16 && return 2
    t == F8E4M3 && return 1
    t == Q1_0 && return 18
    t == Q2_0 && return 18
    t == PQ2_0 && return 34
    t == TQ1_0 && return 54
    t == TQ2_0 && return 66
    t == PTQ1_0 && return 28
    t == PTQ1_0R && return 34
    t == TQ2T && return 34
    t == TQK6 && return 26
    t == TQK7 && return 30
    t == Q4_0 && return 18
    t == Q4_1 && return 20
    t == Q5_0 && return 22
    t == Q5_1 && return 24
    t == Q8_0 && return 34
    t == Q8_1 && return 36
    t == Q8K && return 292
    t == Q2K && return 84
    t == Q3K && return 110
    t == Q4K && return 144
    t == Q5K && return 176
    t == Q6K && return 210
    t == IQ1S && return 50
    t == IQ1M && return 56
    t == IQ2XXS && return 66
    t == IQ2XS && return 74
    t == IQ2S && return 82
    t == IQ3XXS && return 98
    t == IQ3S && return 110
    t == IQ4XS && return 136
    t == IQ4NL && return 18
    t == MXFP4 && return 17
    t == NVFP4 && return 36
    t == MXFP8 && return 33
    error("unknown ggml type id $(Int(t))")
end

row_bytes(t::GgmlType, n::Integer) = (n ÷ block_elems(t)) * block_bytes(t)

@inline f16_to_f32(lo::UInt8, hi::UInt8) =
    Float32(reinterpret(Float16, UInt16(lo) | (UInt16(hi) << 8)))
@inline bf16_to_f32(lo::UInt8, hi::UInt8) =
    reinterpret(Float32, UInt32(UInt16(lo) | (UInt16(hi) << 8)) << 16)
@inline function h(b, o::Int)
    o_1 = o + 1
    f16_to_f32(b[o_1], b[o_1 + 1])
end
@inline f8_e4m3(x::UInt8) = F8_E4M3_LUT[Int(x) + 1]
@inline ue4m3(x::UInt8) = UE4M3_LUT[Int(x) + 1]
@inline mxfp4_scale(e::UInt8) =
    reinterpret(Float32, e < 2 ? UInt32(0x00200000) << e : UInt32(e - 1) << 23)
@inline e8m0_to_f32(e::UInt8) =
    reinterpret(Float32, e == 0 ? UInt32(0x00400000) : UInt32(e) << 23)
@inline mxfp8_value(q::UInt8, d::Float32) = q == 0x80 ? -0.0f0 : f8_e4m3(q) * d

@inline function tq1_trit(v::UInt8, n::Int)
    pow3 = (0x01, 0x03, 0x09, 0x1b, 0x51)
    # u8 wrapping multiply
    w = (UInt32(v) * UInt32(pow3[n + 1])) & 0xff
    Float32((UInt32(w) * 3) >> 8) - 1.0f0
end

@inline function tq_state(qs, t::Int) # qs is AbstractVector{UInt8}, 0-based offset access qs[i+1]
    n = length(qs)
    if n == 32
        s = (UInt32(qs[((t + 31) & 31) + 1]) << 8) | UInt32(qs[t + 1])
    else
        off = (31 - t) * (n ÷ 4)
        bi = off >> 3
        w = i -> UInt32(qs[(i < n ? i : i - n) + 1])
        s = (UInt32(qs[bi + 1]) | (w(bi + 1) << 8) | (w(bi + 2) << 16)) >> (off & 7)
    end
    Int(s & 0x7fff)
end

@inline function tq_points(qs, t::Int)
    s = tq_state(qs, t)
    x = UInt32(s) * UInt32(0x9e3779b1)
    (Int((x >> 21) & 0x7ff), Int((x >> 10) & 0x7ff))
end

@inline function scale_min_k4(j::Int, q, qoff::Int)
    if j < 4
        (UInt8(q[qoff + j + 1] & 63), UInt8(q[qoff + j + 4 + 1] & 63))
    else
        (UInt8((q[qoff + j + 4 + 1] & 0x0F) | ((q[qoff + j - 4 + 1] >> 6) << 4)),
         UInt8((q[qoff + j + 4 + 1] >> 4) | ((q[qoff + j + 1] >> 6) << 4)))
    end
end

@inline function q3k_scales(b, off::Int)
    aux = UInt32[0, 0, 0, 0]
    for i in 0:2
        o = off + 96 + 4 * i + 1
        aux[i + 1] = UInt32(b[o]) | (UInt32(b[o + 1]) << 8) | (UInt32(b[o + 2]) << 16) | (UInt32(b[o + 3]) << 24)
    end
    k1 = UInt32(0x03030303)
    k2 = UInt32(0x0f0f0f0f)
    tmp = aux[3]
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
    aux[4] = ((aux[2] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
    aux[1] = (aux[1] & k2) | ((tmp & k1) << 4)
    aux[2] = (aux[2] & k2) | (((tmp >> 2) & k1) << 4)
    scales = Vector{Int8}(undef, 16)
    for i in 0:3
        a = aux[i + 1]
        for j in 0:3
            scales[4 * i + j + 1] = reinterpret(Int8, UInt8((a >> (8 * j)) & 0xff))
        end
    end
    scales
end

# Dequantize one block of `ty` from `b` at 0-based offset `bo` into dst starting at 1-based offset `doff`
# (dst[doff + i] for i = 0..block_elems-1).
function dequant_block!(dst::AbstractVector{Float32}, doff::Int, ty::GgmlType, b, bo::Int)
    be = block_elems(ty)
    at(i) = b[bo + i + 1]
    @inline put(idx, v) = (dst[doff + idx + 1] = v)

    if ty == F32
        o = bo + 1
        v = reinterpret(Float32, UInt32(b[o]) | (UInt32(b[o+1]) << 8) | (UInt32(b[o+2]) << 16) | (UInt32(b[o+3]) << 24))
        put(0, v)
    elseif ty == BF16 || ty == F16
        put(0, ty == BF16 ? bf16_to_f32(at(0), at(1)) : f16_to_f32(at(0), at(1)))
    elseif ty == F8E4M3
        put(0, f8_e4m3(at(0)))
    elseif ty == Q1_0
        d = h(b, bo)
        for j in 0:127
            bit = (at(2 + j ÷ 8) >> (j % 8)) & 1
            put(j, d * Float32(2 * bit - 1))
        end
    elseif ty == Q2_0 || ty == PQ2_0
        d = h(b, bo)
        nb = block_bytes(ty) - 2
        for j in 0:(nb * 4 - 1)
            q = (at(2 + j ÷ 4) >> (2 * (j % 4))) & 3
            put(j, d * Float32(Int(q) - 1))
        end
        # For Q2_0 block_bytes=18 → 64 values? Wait Rust block_elems(Q2_0)=64, (18-2)*4=64. Correct.
        # For PQ2_0 block_elems=128, block_bytes=34: (34-2)*4=128.
    elseif ty == TQ1_0
        d = h(b, bo + 52)
        i = 0
        for (base, width, count) in ((0, 32, 5), (32, 16, 5), (48, 4, 4))
            for trit in 0:(count - 1)
                for j in 0:(width - 1)
                    put(i, d * tq1_trit(at(base + j), trit))
                    i += 1
                end
            end
        end
    elseif ty == PTQ1_0
        d = h(b, bo + 26)
        o = 0
        for n in 0:4, m in 0:15
            put(o, d * tq1_trit(at(m), n)); o += 1
        end
        for n in 0:4, m in 0:7
            put(o, d * tq1_trit(at(16 + m), n)); o += 1
        end
        for n in 0:3, j in 0:1
            put(o, d * tq1_trit(at(24 + j), n)); o += 1
        end
    elseif ty == TQ2_0
        d = h(b, bo + 64)
        for j in 0:1
            for l in 0:3
                off = 32 * (j * 4 + l)
                for m in 0:31
                    c = (at(32 * j + m) >> (2 * l)) & 3
                    put(off + m, d * Float32(Int(c) - 1))
                end
            end
        end
    elseif ty == TQ2T || ty == TQK6 || ty == TQK7
        d = h(b, bo)
        # qs starts at byte 2, length = block_bytes - 2
        nqs = block_bytes(ty) - 2
        for t in 0:31
            s = tq_state(view(b, (bo + 2 + 1):(bo + 2 + nqs)), t)
            x = UInt32(s) * UInt32(0x9e3779b1)
            pa = Int((x >> 21) & 0x7ff) + 1
            pb = Int((x >> 10) & 0x7ff) + 1
            base = 4 * t
            put(base, d * TQ_LUT[1, pa])
            put(base + 1, d * TQ_LUT[2, pa])
            put(base + 2, d * TQ_LUT[1, pb])
            put(base + 3, d * TQ_LUT[2, pb])
        end
    elseif ty == Q4_0 || ty == Q4_1 || ty == Q5_0 || ty == Q5_1
        high = ty in (Q5_0, Q5_1)
        offset = ty in (Q4_1, Q5_1)
        start = offset ? 4 : 2
        d = h(b, bo)
        offval = offset ? h(b, bo + 2) : 0.0f0
        qh = high ? UInt32(at(start)) | (UInt32(at(start+1)) << 8) | (UInt32(at(start+2)) << 16) | (UInt32(at(start+3)) << 24) : UInt32(0)
        qs = start + (high ? 4 : 0)
        zero = offset ? 0 : (high ? 16 : 8)
        for j in 0:15
            q = at(qs + j)
            lo = Int(q & 0x0f) | (Int((qh >> j) & 1) * 16)
            hi = Int(q >> 4) | (Int((qh >> (j + 16)) & 1) * 16)
            put(j, d * Float32(lo - zero) + (offset ? offval : 0.0f0))
            put(j + 16, d * Float32(hi - zero) + (offset ? offval : 0.0f0))
        end
    elseif ty == Q8_0 || ty == Q8_1
        d = h(b, bo)
        start = ty == Q8_1 ? 4 : 2
        for j in 0:31
            q = reinterpret(Int8, at(start + j))
            put(j, d * Float32(q))
        end
    elseif ty == Q8K
        d = reinterpret(Float32, UInt32(at(0)) | (UInt32(at(1)) << 8) | (UInt32(at(2)) << 16) | (UInt32(at(3)) << 24))
        for j in 0:255
            put(j, d * Float32(reinterpret(Int8, at(4 + j))))
        end
    elseif ty == Q2K
        d = h(b, bo + 80); min = h(b, bo + 82)
        q = 16; is = 0; o = 0
        for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    s = at(is); is += 1
                    dl = d * Float32(s & 0x0f)
                    ml = min * Float32(s >> 4)
                    for l in 0:15
                        code = (at(q + l + 16 * half) >> shift) & 3
                        put(o, dl * Float32(code) - ml)
                        o += 1
                    end
                end
            end
            q += 32
        end
    elseif ty == Q3K
        d_all = h(b, bo + 108)
        scales = q3k_scales(b, bo)
        q = 32; is = 0; o = 0; mask = 1
        for _ in 0:1
            for shift in (0, 2, 4, 6)
                for half in 0:1
                    dl = d_all * Float32(scales[is + 1] - 32)
                    is += 1
                    for l in 0:15
                        i = l + 16 * half
                        v = Int((at(q + i) >> shift) & 3) - ((at(i) & mask) != 0 ? 0 : 4)
                        put(o, dl * Float32(v))
                        o += 1
                    end
                end
                mask <<= 1
            end
            q += 32
        end
    elseif ty == Q4K
        d = h(b, bo); min = h(b, bo + 2)
        sc = 4
        q = 16; o = 0
        for j in 0:3
            (s1, m1) = scale_min_k4(2 * j, b, bo + sc)
            (s2, m2) = scale_min_k4(2 * j + 1, b, bo + sc)
            d1 = d * Float32(s1); m1v = min * Float32(m1)
            d2 = d * Float32(s2); m2v = min * Float32(m2)
            for l in 0:31
                put(o + l, d1 * Float32(at(q + l) & 0x0f) - m1v)
                put(o + 32 + l, d2 * Float32(at(q + l) >> 4) - m2v)
            end
            q += 32; o += 64
        end
    elseif ty == Q5K
        d = h(b, bo); min = h(b, bo + 2)
        sc = 4
        q = 48; o = 0; u1 = UInt8(1); u2 = UInt8(2)
        for j in 0:3
            (s1, m1) = scale_min_k4(2 * j, b, bo + sc)
            (s2, m2) = scale_min_k4(2 * j + 1, b, bo + sc)
            d1 = d * Float32(s1); m1v = min * Float32(m1)
            d2 = d * Float32(s2); m2v = min * Float32(m2)
            for l in 0:31
                code = Int(at(q + l) & 0x0f) | ((at(16 + l) & u1) != 0 ? 16 : 0)
                put(o + l, d1 * Float32(code) - m1v)
                code2 = Int(at(q + l) >> 4) | ((at(16 + l) & u2) != 0 ? 16 : 0)
                put(o + 32 + l, d2 * Float32(code2) - m2v)
            end
            q += 32; o += 64; u1 <<= 2; u2 <<= 2
        end
    elseif ty == Q6K
        d = h(b, bo + 208)
        for n in 0:1
            ql = 64 * n
            qh = 128 + 32 * n
            sc = 192 + 8 * n
            yo = 128 * n
            for l in 0:31
                is = l ÷ 16
                q1 = (Int(at(ql + l) & 0x0f) | ((Int(at(qh + l)) & 3) << 4)) - 32
                q2 = (Int(at(ql + l + 32) & 0x0f) | (((Int(at(qh + l)) >> 2) & 3) << 4)) - 32
                q3 = (Int(at(ql + l) >> 4) | (((Int(at(qh + l)) >> 4) & 3) << 4)) - 32
                q4 = (Int(at(ql + l + 32) >> 4) | (((Int(at(qh + l)) >> 6) & 3) << 4)) - 32
                put(yo + l, (d * Float32(reinterpret(Int8, at(sc + is + 0)))) * Float32(q1))
                put(yo + l + 32, (d * Float32(reinterpret(Int8, at(sc + is + 2)))) * Float32(q2))
                put(yo + l + 64, (d * Float32(reinterpret(Int8, at(sc + is + 4)))) * Float32(q3))
                put(yo + l + 96, (d * Float32(reinterpret(Int8, at(sc + is + 6)))) * Float32(q4))
            end
        end
    elseif ty == IQ1S
        d = h(b, bo)
        for ib in 0:7
            qh = Int(at(34 + 2 * ib)) | (Int(at(35 + 2 * ib)) << 8)
            dl = d * Float32(2 * ((qh >> 12) & 7) + 1)
            delta = (qh & 0x8000) != 0 ? -1 : 1
            for l in 0:3
                gidx = Int(at(2 + 4 * ib + l)) | (((qh >> (3 * l)) & 7) << 8)
                grid = IQ1S_GRID[gidx + 1]
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif ty == IQ1M
        sc = [Int(at(48 + 2 * i)) | (Int(at(49 + 2 * i)) << 8) for i in 0:3]
        dbits = ((sc[1] >> 12) | ((sc[2] >> 8) & 0xf0) | ((sc[3] >> 4) & 0xf00) | (sc[4] & 0xf000)) & 0xffff
        d = Float32(reinterpret(Float16, UInt16(dbits)))
        for ib in 0:7
            for l in 0:3
                dl = d * Float32(2 * ((sc[ib ÷ 2 + 1] >> (6 * (ib % 2) + 3 * (l ÷ 2))) & 7) + 1)
                qh = Int(at(32 + 2 * ib + l ÷ 2)) >> (4 * (l % 2))
                gidx = Int(at(4 * ib + l)) | ((qh & 7) << 8)
                grid = IQ1S_GRID[gidx + 1]
                delta = (qh & 8) != 0 ? -1 : 1
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    put(32 * ib + 8 * l + j, dl * 0.125f0 * Float32(8 * Int(g) + delta))
                end
            end
        end
    elseif ty == IQ2XXS
        d = h(b, bo)
        for ib in 0:7
            qs0 = 2 + 8 * ib
            aux = UInt32(at(qs0 + 4)) | (UInt32(at(qs0 + 5)) << 8) | (UInt32(at(qs0 + 6)) << 16) | (UInt32(at(qs0 + 7)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.25f0
            for l in 0:3
                grid = IQ2XXS_GRID[Int(at(qs0 + l)) + 1]
                signs = KSIGNS_IQ2XS[Int((aux >> (7 * l)) & 127) + 1]
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (signs & (UInt8(1) << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(g) * sgn))
                end
            end
        end
    elseif ty == IQ2XS
        d = h(b, bo)
        scales = 66
        for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(scales + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(scales + ib) >> 4)) * 0.25f0
            for l in 0:3
                o = 2 + 2 * (4 * ib + l)
                q = Int(at(o)) | (Int(at(o + 1)) << 8)
                grid = IQ2XS_GRID[(q & 511) + 1]
                signs = KSIGNS_IQ2XS[((q >> 9) & 127) + 1]
                db = l < 2 ? db0 : db1
                for j in 0:7
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (signs & (UInt8(1) << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(g) * sgn))
                end
            end
        end
    elseif ty == IQ2S
        d = h(b, bo)
        qs0 = 2; signs0 = 34; qh0 = 66; scales0 = 74
        for ib in 0:7
            db0 = d * (0.5f0 + Float32(at(scales0 + ib) & 0x0f)) * 0.25f0
            db1 = d * (0.5f0 + Float32(at(scales0 + ib) >> 4)) * 0.25f0
            for l in 0:3
                gidx = Int(at(qs0 + 4 * ib + l)) | (((Int(at(qh0 + ib)) << (8 - 2 * l)) & 0x300) >> 0)
                gidx &= 1023
                grid = IQ2S_GRID[gidx + 1]
                sg = at(signs0 + 4 * ib + l)
                db = l < 2 ? db0 : db1
                for j in 0:8 - 1
                    g = reinterpret(Int8, UInt8((grid >> (8 * j)) & 0xff))
                    sgn = (sg & (UInt8(1) << j)) != 0 ? -1 : 1
                    put(32 * ib + 8 * l + j, db * Float32(Int(g) * sgn))
                end
            end
        end
    elseif ty == IQ3XXS
        d = h(b, bo)
        qs0 = 2; ss0 = 66
        for ib in 0:7
            aux = UInt32(at(ss0 + 4 * ib)) | (UInt32(at(ss0 + 4 * ib + 1)) << 8) | (UInt32(at(ss0 + 4 * ib + 2)) << 16) | (UInt32(at(ss0 + 4 * ib + 3)) << 24)
            db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
            for l in 0:3
                signs = KSIGNS_IQ2XS[Int((aux >> (7 * l)) & 127) + 1]
                g1 = IQ3XXS_GRID[Int(at(qs0 + 8 * ib + 2 * l)) + 1]
                g2 = IQ3XXS_GRID[Int(at(qs0 + 8 * ib + 2 * l + 1)) + 1]
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (signs & (UInt8(1) << j)) != 0 ? -1 : 1
                    s2 = (signs & (UInt8(1) << (j + 4))) != 0 ? -1 : 1
                    put(o + j, db * Float32(Int(reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))) * s1))
                    put(o + j + 4, db * Float32(Int(reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))) * s2))
                end
            end
        end
    elseif ty == IQ3S
        d = h(b, bo)
        qs0 = 2; qh0 = 66; signs0 = 74; sc0 = 106
        for ib in 0:7
            db = d * Float32(1 + 2 * ((at(sc0 + ib ÷ 2) >> (4 * (ib % 2))) & 0x0f))
            for l in 0:3
                hb = Int(at(qh0 + ib))
                gidx1 = Int(at(qs0 + 8 * ib + 2 * l)) | (((hb << (8 - 2 * l)) & 256) >> 0)
                gidx2 = Int(at(qs0 + 8 * ib + 2 * l + 1)) | (((hb << (7 - 2 * l)) & 256) >> 0)
                g1 = IQ3S_GRID[(gidx1 & 511) + 1]
                g2 = IQ3S_GRID[(gidx2 & 511) + 1]
                sg = at(signs0 + 4 * ib + l)
                o = 32 * ib + 8 * l
                for j in 0:3
                    s1 = (sg & (UInt8(1) << j)) != 0 ? -1 : 1
                    s2 = (sg & (UInt8(1) << (j + 4))) != 0 ? -1 : 1
                    put(o + j, db * Float32(Int(reinterpret(Int8, UInt8((g1 >> (8 * j)) & 0xff))) * s1))
                    put(o + j + 4, db * Float32(Int(reinterpret(Int8, UInt8((g2 >> (8 * j)) & 0xff))) * s2))
                end
            end
        end
    elseif ty == IQ4XS
        d = h(b, bo)
        sh = Int(at(2)) | (Int(at(3)) << 8)
        sl0 = 4; qs0 = 8
        for ib in 0:7
            ls = Int((at(sl0 + ib ÷ 2) >> (4 * (ib % 2))) & 0x0f) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * Float32(ls - 32)
            for j in 0:15
                q = at(qs0 + 16 * ib + j)
                put(32 * ib + j, dl * Float32(KVALUES_IQ4NL[Int(q & 0x0f) + 1]))
                put(32 * ib + j + 16, dl * Float32(KVALUES_IQ4NL[Int(q >> 4) + 1]))
            end
        end
    elseif ty == IQ4NL
        d = h(b, bo)
        for j in 0:15
            q = at(2 + j)
            put(j, d * Float32(KVALUES_IQ4NL[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(KVALUES_IQ4NL[Int(q >> 4) + 1]))
        end
    elseif ty == MXFP4
        d = mxfp4_scale(at(0))
        for j in 0:15
            q = at(1 + j)
            put(j, d * Float32(KVALUES_FP4[Int(q & 0x0f) + 1]))
            put(j + 16, d * Float32(KVALUES_FP4[Int(q >> 4) + 1]))
        end
    elseif ty == NVFP4
        for s in 0:3
            d = ue4m3(at(s))
            for j in 0:7
                q = at(4 + 8 * s + j)
                put(16 * s + j, d * Float32(KVALUES_FP4[Int(q & 0x0f) + 1]))
                put(16 * s + j + 8, d * Float32(KVALUES_FP4[Int(q >> 4) + 1]))
            end
        end
    elseif ty == MXFP8
        d = e8m0_to_f32(at(0))
        for j in 0:31
            put(j, mxfp8_value(at(1 + j), d))
        end
    else
        error("unsupported dequant type $ty")
    end
    return dst
end

function dequant_row!(ty::GgmlType, src::AbstractVector{UInt8}, dst::AbstractVector{Float32})
    be = block_elems(ty)
    bb = block_bytes(ty)
    n = length(dst)
    if ty == F32
        @inbounds for i in 1:n
            o = 4 * (i - 1)
            dst[i] = reinterpret(Float32, UInt32(src[o+1]) | (UInt32(src[o+2]) << 8) |
                                            (UInt32(src[o+3]) << 16) | (UInt32(src[o+4]) << 24))
        end
        return dst
    elseif ty == BF16
        @inbounds for i in 1:n
            o = 2 * (i - 1)
            dst[i] = bf16_to_f32(src[o+1], src[o+2])
        end
        return dst
    end
    nblocks = n ÷ be
    @inbounds for blk in 0:(nblocks - 1)
        dequant_block!(dst, blk * be, ty, src, blk * bb)
    end
    return dst
end

function dequant_row(ty::GgmlType, src::AbstractVector{UInt8})
    n = (length(src) ÷ block_bytes(ty)) * block_elems(ty)
    dst = Vector{Float32}(undef, n)
    dequant_row!(ty, src, dst)
    dst
end

function dequant_bytes(ty::GgmlType, bytes::AbstractVector{UInt8})
    dequant_row(ty, bytes)
end

# Read a raw row from a device-mapped tensor view. `off` is 0-based byte offset.
function dequant_row_at(ty::GgmlType, base::Vector{UInt8}, off::Integer, cols::Integer)
    rb = row_bytes(ty, cols)
    src = unsafe_wrap(Array, Ptr{UInt8}(pointer(base) + off), rb; own = false)
    dst = Vector{Float32}(undef, cols)
    dequant_row!(ty, src, dst)
    dst
end

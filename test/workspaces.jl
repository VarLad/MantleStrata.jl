@testset "Reusable sampling storage" begin
    rng = MersenneTwister(179)
    for k in (0, 1, 40, 128, 129, 256)
        s = Sampler(temp=0.8, top_k=k, top_p=0.93, min_p=0.01)
        sizehint!(s.hist, 64)
        for n in (2048, 25, 1024)
            x = Float32.(rand(rng, -5:5, n))
            peak = maximum(x)
            full = [(i-1, exp((l-peak)/s.temp)) for (i,l) in enumerate(x)]
            ref = InferStrata.filter_candidates!(s, full)
            @test InferStrata.candidates!(s, x) == ref
            pick!(s, x)
            @test (@allocated pick!(s, x)) == 0
        end
    end
end

@testset "Dense CPU workspace" begin
    mktempdir() do dir
        m = model_load(open_gguf(build_dense_qwen3(joinpath(dir, "tiny.gguf"))))
        @test_throws ArgumentError DecodeWorkspace(m; context=0)
        for kv in (:f16, :f32, :q8, :q4, :q5, :q2)
            ref = State(m.cfg; kv_precision=kv)
            st = State(m.cfg; kv_precision=kv)
            ws = reserve_decode!(DecodeWorkspace(m; context=32), st)
            for i in 1:8
                expected = first(step_h(m, ref, i))
                @test step!(ws, st, i) ≈ expected atol=1f-4
            end
            @test (@allocated step!(ws, st, 9)) == 0
            @test st.pos == 9
        end
        st = State(m.cfg)
        logits = prefill!(m, st, [1,2])
        saved = copy(logits)
        @test step!(m, st, 3) !== logits
        @test logits == saved
    end
end

@testset "Packed KV heads preserve scalar arithmetic" begin
    rng = MersenneTwister(32)
    # Include odd block counts and wrap a three-slot cache. Compare against
    # the independent scalar reader, not another call to the fast path.
    for mode in (:q8, :q4, :q5, :q2), hd in (32, 64, 96, 128)
        k = InferStrata.KvBuf(mode; hd=hd, nkv=2)
        for pos in 0:3
            InferStrata.kwrite_row!(k, pos, randn(rng, Float32, 2hd), 3)
            slot = mod(pos, 3)
            for head in 2slot:2slot+1
                q = randn(rng, Float32, hd)
                y = copy(q)
                weight = -0.317f0
                expected = 0f0
                for i in 1:hd
                    value = InferStrata.kv_load_q(k, head, i-1)
                    expected += q[i] * value
                    y[i] += weight * value
                end
                @test isequal(InferStrata.kdot(k, head*hd, q), expected)
                @test isequal(InferStrata.kaxpy!(k, head*hd, weight, q), y)
            end
        end
    end
end

# Compare the entire state, not just argmax. A single rounded KV entry or a
# reordered expert sum can first become visible several tokens later.
function check_hybrid_state(actual, expected)
    @test actual.pos == expected.pos
    @test actual.rope_pos == expected.rope_pos
    @test actual.ple_prev == expected.ple_prev
    @test isequal(actual.ple_hist, expected.ple_hist)
    for (a, b) in zip(actual.layers, expected.layers)
        if a isa InferStrata.RecurrentState
            @test isequal(a.conv, b.conv)
            @test isequal(a.s, b.s)
        else
            @test isequal(a.ik, b.ik)
            for (x, y) in ((a.k, b.k), (a.v, b.v))
                @test isequal(x.data32, y.data32)
                @test isequal(x.data16, y.data16)
                @test x.data8 == y.data8
            end
        end
    end
end

@testset "Qwen4 hybrid CPU workspace" begin
    # Match the ARM64 reference's reduction tree exactly. Keep the reference
    # path on other architectures until it has been qualified there as well.
    if Sys.ARCH === :aarch64
        mktempdir() do dir
            for (name, features) in (("dense", (;moe=false)), ("moe", (;moe=true)),
                    ("sparse", (;moe=true, qsa=true, ple=true, mtp=true, mrope=true)))
                path = joinpath(dir, name * ".gguf")
                build_synthetic_qwen4(path; features...)
                m = model_load(open_gguf(path))
                @test_throws ArgumentError HybridWorkspace(m; context=0)
                for kv in (:f16, :f32, :q8, :q4, :q5, :q2)
                    st = State(m.cfg; kv_precision=kv)
                    ref = State(m.cfg; kv_precision=kv)
                    ws = reserve_decode!(HybridWorkspace(m; context=32), st)
                    # The fixture selects two groups of four. Token twelve
                    # crosses the first selection boundary, then a tail grows.
                    for token in 1:17
                        logits, hidden = step_h(m, ref, token)
                        y = step!(ws, st, token)
                        @test all(isfinite, y)
                        @test isequal(y, logits)
                        @test isequal(ws.residual, hidden)
                        check_hybrid_state(st, ref)
                    end
                    @test (@allocated step!(ws, st, 18)) == 0
                    @test (@allocated step!(ws, st, 19)) == 0
                    @test (@allocated step!(ws, st, 20)) == 0
                end
                # Public results own their memory even if the caller advances
                # the stream, rolls back, and replays the same next token.
                st = State(m.cfg)
                first_result = prefill!(m, st, [1,2,3])
                saved = copy(first_result)
                InferStrata.save_state!(st)
                next_result = step!(m, st, 4)
                InferStrata.restore_state!(st)
                @test isequal(next_result, step!(m, st, 4))
                @test isequal(first_result, saved)
                @test st.workspace isa HybridWorkspace
            end
        end
    end
    # Routing ties at the cutoff must prefer the lowest zero-based IDs.
    ids = Int[]
    for k in (0, 1, 3, 5, 6)
        scores = Float32[0.1, 0.9, 0.5, 0.5, 0.9]
        @test InferStrata.select_indices!(ids, scores, k) == InferStrata.top_k(scores, k)
    end
end

@testset "Grouped attention reuses packed rows" begin
    # Sparse indices crossing a ring boundary must retain their given order.
    # Mixed key/value precision catches accidental sharing of the format ID.
    rng = MersenneTwister(918)
    hd, nh, nkv, window = 64, 8, 2, 32
    cells = [11, 14, 17, 25, 30, 31, 32, 35, 38]
    q = randn(rng, Float32, hd*nh)
    for (km, vm) in ((:q4,:q5), (:q5,:q2), (:q2,:q4))
        kc = InferStrata.KvBuf(km; hd, nkv)
        vc = InferStrata.KvBuf(vm; hd, nkv)
        for pos in 0:38, k in (kc, vc)
            InferStrata.kwrite_row!(k, pos, randn(rng, Float32, hd*nkv), window)
        end
        ref = zeros(Float32, length(q))
        for h in 0:nh-1
            g = h ÷ (nh ÷ nkv)
            qh = view(q, h*hd+1:(h+1)*hd)
            oh = view(ref, h*hd+1:(h+1)*hd)
            offsets = [(mod(t,window)*nkv+g)*hd for t in cells]
            sc = [InferStrata.kdot(kc, off, qh)*0.125f0 for off in offsets]
            InferStrata.softmax!(sc)
            for (off, w) in zip(offsets, sc)
                InferStrata.kaxpy!(vc, off, w, oh)
            end
        end
        scores = zeros(Float32, nh*length(cells)+nkv*hd)
        out = similar(ref)
        for parallel in (false,true)
            for repeat in 1:2
                fill!(out, 0f0)
                bytes = @allocated InferStrata.grouped_attention!(out, scores, q,
                    kc, vc, cells, window, hd, nh, nkv, 0.125f0, parallel)
                @test isequal(out, ref)
                if repeat == 2
                    @test bytes == 0
                end
            end
        end
    end
end

@testset "Packed decode partitions" begin
    # Compare both dispatch paths with the scalar decoder. Nonzero offsets
    # and uneven partitions expose writes into another worker's scratch.
    rng = MersenneTwister(732)
    for ty in (InferStrata.Q4K, InferStrata.Q5K, InferStrata.Q6K, InferStrata.Q4_0)
        be, bb = InferStrata.block_elems(ty), InferStrata.block_bytes(ty)
        src = rand(rng, UInt8, 7 + 10*bb)
        for i in 0:9
            # Keep block scales finite. Q6_K stores its scale at the end,
            # after signed group scales. Exercise both Int8 extremes.
            if ty == InferStrata.Q6K
                src[200+i*bb:201+i*bb] .= UInt8[0x80, 0x7f]
                src[216+i*bb:217+i*bb] .= UInt8[0x53, 0x38]
            else
                src[8+i*bb:11+i*bb] .= UInt8[0x53, 0x38, 0x17, 0x34]
            end
        end
        x = randn(rng, Float32, 2*be)
        ref = zeros(Float32, 5)
        row = similar(x)
        for r in 0:4
            InferStrata.dequant_row!(ty, view(src, 8+2*r*bb:7+2*(r+1)*bb), row)
            row .*= 0.7f0
            ref[r+1] = InferStrata.decode_dot(row, 0, x, length(x))
        end
        for format in (Int(ty), Val(Int(ty)))
            out = fill(NaN32, 5)
            scratch = zeros(Float32, 4*be)
            for j in (2, 1)
                InferStrata.decode_partition!(out, scratch, src, 7, x, 0.7f0, be, bb, 2, format, j, 2)
            end
            @test isequal(out, ref)
        end

        if ty in (InferStrata.Q4K, InferStrata.Q5K, InferStrata.Q6K)
            # Force the unit-scale path. Compare raw bits, including signed
            # zeros, against the staged kernel selected by the integer ID.
            for blocks in (1, 2, 5)
                input = randn(rng, Float32, blocks*be)
                scratch = fill(NaN32, length(input))
                expected, actual = zeros(Float32, 2), zeros(Float32, 2)
                InferStrata.decode_partition!(expected, scratch, src, 7, input, 1f0, be, bb, blocks, Int(ty), 1, 1)
                fill!(scratch, NaN32)
                InferStrata.decode_partition!(actual, scratch, src, 7, input, 1f0, be, bb, blocks, Val(Int(ty)), 1, 1)
                @test reinterpret(UInt32, actual) == reinterpret(UInt32, expected)
                if Sys.ARCH === :aarch64
                    @test all(isnan, scratch)
                end
            end
        end
    end
end

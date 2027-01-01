using Test
using Random
using JSON
import Mantle
using InferStrata
using InferStrata: F32, F16, BF16, F8E4M3, Q2K, Q3K, Q4K, Q5K, Q6K, Q8_0,
    IQ2XS, IQ3XXS, IQ4XS, TQ1_0, TQ2_0, TQ2T, TQK6, TQK7

include(joinpath(@__DIR__, "helpers.jl"))

# External test data can be shared across checkouts without copying it.
const FIXDIR = get(ENV, "RUSTINGSTRATA_FIXTURES",
                   joinpath(@__DIR__, "..", "reference", "RustingStrata", "tests", "fixtures"))

@testset "InferStrata Qwen4 port" begin
include("workspaces.jl")

@testset "Sampling order and penalties" begin
    # Compare against a full sort, especially when ties cross the cutoff.
    rng = MersenneTwister(42)
    for n in (1, 17, 1024), k in (0, 1, 8, n, n + 1)
        c = shuffle(rng, [(i, Float32(i % 5 + 1)) for i in 0:n-1])
        ref = sort(c; by=x -> (-x[2], x[1]))
        k > 0 && resize!(ref, min(k, n))
        @test InferStrata.filter_candidates!(Sampler(top_k=k), c) == ref
    end
    for (s, expected) in ((Sampler(), 4f0), (Sampler(repeat=2, frequency=0.5), 1f0))
        append!(s.hist, (0, 0))
        @test InferStrata.apply_penalties!(s, Float32[4]) == [expected]
    end
end

@testset "quantization CPU fixtures" begin
    cases = [("F32", F32), ("BF16", BF16), ("Q8_0", Q8_0), ("Q2_K", Q2K), ("Q3_K", Q3K),
             ("Q4_K", Q4K), ("Q5_K", Q5K), ("Q6_K", Q6K), ("IQ2_XS", IQ2XS),
             ("IQ3_XXS", IQ3XXS), ("IQ4_XS", IQ4XS), ("TQ1_0", TQ1_0), ("TQ2_0", TQ2_0),
             ("TQ2_T", TQ2T), ("TQK6", TQK6), ("TQK7", TQK7)]
    for (name, ty) in cases
        raw = read(joinpath(FIXDIR, name * ".raw"))
        want = copy(reinterpret(Float32, read(joinpath(FIXDIR, name * ".f32"))))
        got = InferStrata.dequant_row(ty, raw)
        @test length(got) == length(want)
        @test maximum(abs.(got .- want) ./ max.(abs.(want), 1.0f0)) <= 1e-6
    end
end

@testset "GGUF/config/weights splits" begin
    p = tempname() * ".gguf"
    build_synthetic_qwen4(p; qsa=true, moe=true, ple=true, tokenizer=true, mtp=true, mrope=true)
    g = InferStrata.open_gguf(p)
    c = InferStrata.config_from_gguf(g)
    @test c.arch == "qwen4exp"
    @test c.n_layer == 2 && c.n_nextn == 1
    @test c.hc_n == 4 && c.hc_rank == 64
    @test c.n_embd_ple == 32
    @test c.idx_top_k == 8
    @test c.q_gate && !c.k_interleave
    m = InferStrata.model_load(g)
    @test m.cfg.n_layer == 2
end

@testset "tokenizer and chat template" begin
    p = tempname() * ".gguf"
    build_synthetic_qwen4(p; qsa=false, moe=false, ple=false, tokenizer=true)
    g = InferStrata.open_gguf(p)
    tok = InferStrata.tokenizer_from_gguf(g)
    @test InferStrata.vocab_size(tok) == 262
    for s in ["Hello world!", "Grüße aus München", "東京は日本の首都です。", "<|im_start|>user\nHi<|im_end|>"]
        ids = InferStrata.encode(tok, s)
        @test InferStrata.decode(tok, ids) == s
    end
    @test 257 in InferStrata.eos_ids(tok)

    t = Template(:qwen4, nothing)
    u = [Msg("user", "Hi")]
    @test render(t, u, Any[]; think=true) ==
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    @test render(t, u, Any[]; think=false) ==
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"

    tool = InferStrata.tool_def(JSON.parse("""{"type":"function","function":{"name":"add","description":"add","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}}}"""))
    txt = "Hi<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>"
    @test parse_calls(t, txt, [tool]) == ("Hi", [("add", "{\"a\": 2, \"b\": 3}")])
    @test InferStrata.detect_template("Reasoning effort is set to <think> content").kind == :qwen4
end

@testset "options and SSD/arena flags" begin
    o = InferStrata.parse_options(["--model", "m.gguf", "--gpu", "--kv=q8", "--ctx", "512",
        "--vram-margin", "256", "--arena", "--pin", "--prefill-cpu", "--ple-rows", "disk",
        "--threads", "4", "--mtp", "1", "--api-key", "secret"])
    @test o.gpu && o.kv == :q8 && o.kv_given && o.ctx == 512
    @test o.vram_margin == 256 && o.arena && o.pin && o.prefill_cpu
    @test o.ple_rows == :disk && o.threads == 4 && o.mtp == 1
    @test o.api_key == "secret"

    p = tempname() * ".gguf"
    build_synthetic_qwen4(p; qsa=false, moe=false, ple=false)
    g = InferStrata.open_gguf(p)
    ok, total, avail = InferStrata.arena_apply!(g; spare_bytes=0)
    @test ok && g.meta["_arena"] == true
end

@testset "CPU reference Qwen4 synthetic features and KV types" begin
    for kw in [(qsa=false, moe=false, ple=false), (qsa=true,), (moe=true,), (ple=true,),
               (qsa=true, moe=true, ple=true, mtp=true, mrope=true)]
        p = tempname() * ".gguf"
        build_synthetic_qwen4(p; kw...)
        m = InferStrata.model_load(InferStrata.open_gguf(p))
        stf = State(m.cfg; kv_precision=:f32)
        ref = [InferStrata.step!(m, stf, t) for t in 1:8]
        @test length(ref[end]) == m.cfg.n_vocab
        for kv in (:f16, :q8, :q4, :q5, :q2)
            st = State(m.cfg; kv_precision=kv)
            got = [InferStrata.step!(m, st, t) for t in 1:8]
            @test length(got[end]) == m.cfg.n_vocab
            @test all(isfinite, got[end])
            @test InferStrata.argmax(got[end]) == InferStrata.argmax(ref[end]) || kv in (:q2, :q4)
        end
        # PLE rows and history
        if hasproperty(m, :ple) && m.ple !== nothing
            prev = [-1, -1]
            r = InferStrata.ple_rows(m, prev, 5)
            @test length(r) == 2 && !isempty(r)
            @test prev == [5, -1]
        end
    end
end

@testset "PLE SSD read modes" begin
    p = tempname() * ".gguf"
    build_synthetic_qwen4(p; qsa=false, moe=false, ple=true)
    out = []
    for mode in (:auto, :ram, :disk)
        g = InferStrata.open_gguf(p)
        m = InferStrata.model_load(g; ple_rows=mode)
        st = State(m.cfg)
        lg = InferStrata.step!(m, st, 5)
        push!(out, lg)
    end
    @test out[1] == out[2] || maximum(abs.(out[1] .- out[2])) < 1e-6
    @test out[1] == out[3] || maximum(abs.(out[1] .- out[3])) < 1e-6
end

has_gpu = try Base.invokelatest(InferStrata.backend_functional, InferStrata.backend_for(:vulkan)) catch; false end
if has_gpu
    @testset "Vulkan GPU dequant (Q6_K, IQ3_XXS, K-quants, IQ)" begin
        ctx = InferStrata.gpu_context()
        dev = ctx.dev; tabs = InferStrata.gpu_tables_args(dev, ctx.tables)
        cases = [("IQ3_XXS", IQ3XXS), ("Q6_K", Q6K), ("Q4_K", Q4K), ("Q5_K", Q5K),
                 ("Q3_K", Q3K), ("Q2_K", Q2K), ("Q8_0", Q8_0), ("IQ2_XS", IQ2XS),
                 ("IQ4_XS", IQ4XS), ("BF16", BF16)]
        for (name, ty) in cases
            raw = read(joinpath(FIXDIR, name * ".raw"))
            want = copy(reinterpret(Float32, read(joinpath(FIXDIR, name * ".f32"))))
            isfloat = ty in (F32, F16, BF16, F8E4M3)
            be = isfloat ? 32 : InferStrata.block_elems(ty)
            bb = isfloat ? InferStrata.block_bytes(ty) * 32 : InferStrata.block_bytes(ty)
            cols = (length(want) ÷ be) * be
            bpr = cols ÷ be
            src = Mantle.devicearray(dev, raw)
            out = Mantle.devicearray(dev, zeros(Float32, length(want)))
            InferStrata.dequant_rows_kernel!(dev, 256)(out, src, 0, 0, 1, cols, Val(Int(ty)),
                be, bb, bpr, 1.0f0, tabs...; ndrange=(bpr, 1))
            Mantle.waitidle(dev)
            got = Array(out)
            @test maximum(abs.(got .- want) ./ max.(abs.(want), 1.0f0)) <= 1e-5
        end
    end

    @testset "Vulkan batched prefill matches CPU" begin
        p = tempname() * ".gguf"
        build_synthetic_qwen4(p; qsa=true, moe=true, ple=true, tokenizer=true, mtp=true, mrope=true)
        m = InferStrata.model_load(InferStrata.open_gguf(p))
        toks = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        stc = State(m.cfg; kv_precision=:f16)
        lg_cpu = InferStrata.prefill!(m, stc, toks)
        opts = InferStrata.parse_options(["--gpu", "--kv", "f16", "--short", "1", "--chunk", "64"])
        # Force the zero-slot case even on machines with ample device memory.
        for budget in (get(ENV, "STRATA_EXPERT_MB", nothing), "0")
            gm = withenv("STRATA_EXPERT_MB" => budget) do
                InferStrata.gpu_model_load(m; opts=opts, ctx=64)
            end
            if budget == "0"
                @test gm.expert_stage_n == 0
                @test isempty(gm.expert_owner_slot)
            end
            stg = InferStrata.gpu_state_new(gm; ctx=64)
            lg_gpu = InferStrata.gpu_prefill!(gm, stg, toks)
            @test InferStrata.argmax(lg_cpu) == InferStrata.argmax(lg_gpu)
            @test maximum(abs.(lg_cpu .- lg_gpu)) < 2e-3
            Mantle.waitidle(gm.ctxgpu.dev)
        end
    end

    @testset "Vulkan GPU model matches CPU (QSA, MoE, PLE, MTP, KV q8/q4/q5/q2)" begin
        p = tempname() * ".gguf"
        build_synthetic_qwen4(p; qsa=true, moe=true, ple=true, tokenizer=true, mtp=true, mrope=true)
        m = InferStrata.model_load(InferStrata.open_gguf(p))
        for kv in (:f16, :q8, :q4, :q5, :q2)
            gm = InferStrata.gpu_model_load(m; opts=InferStrata.parse_options(["--gpu", "--kv", String(kv)]), ctx=64)
            stg = InferStrata.gpu_state_new(gm; ctx=64)
            stc = State(m.cfg; kv_precision=kv)
            ok = true
            maxd = 0.0f0
            for t in 1:8
                a = InferStrata.step!(m, stc, t)
                b = InferStrata.gpu_step!(gm, stg, t)
                maxd = max(maxd, maximum(abs.(a .- b)))
                ok &= (InferStrata.argmax(a) == InferStrata.argmax(b))
            end
            @test ok
            @test maxd < 2e-3
            # MTP on GPU vs CPU
            stc2 = State(m.cfg; kv_precision=kv); mtpc = InferStrata.Mtp(m.cfg; kv_precision=kv)
            lg1, hid1 = InferStrata.step_h(m, stc2, 3)
            ml1, _ = InferStrata.mtp_step(m, mtpc, hid1, 4)
            mtpg = InferStrata.gpu_mtp_new(gm; ctx=64)
            gm.in_prefill = false
            logits_g, hid_g = InferStrata.gpu_step_h!(gm, stg, 0)
            # reset fresh for MTP comparison after step 3
            stg2 = InferStrata.gpu_state_new(gm; ctx=64)
            _, hidg = InferStrata.gpu_step_h!(gm, stg2, 3)
            gm1, _ = InferStrata.gpu_mtp_step!(gm, mtpg, hidg, 4)
            @test InferStrata.argmax(gm1) == InferStrata.argmax(ml1) || kv in (:q4, :q5, :q2)
            Mantle.waitidle(gm.ctxgpu.dev)
        end
    end

    @testset "Vulkan GPU quantized Q6_K/IQ3_XXS model matches CPU" begin
        # Build a small 256-dim model where quantized matrices have whole 256-value blocks.
        p = tempname() * ".gguf"
        q6raw = read(joinpath(FIXDIR, "Q6_K.raw"))[1:210]
        iqraw = read(joinpath(FIXDIR, "IQ3_XXS.raw"))[1:98]
        n_embd = 256; n_head = 4; n_head_kv = 2; hd = 64; hc = 2; hc_rank = 64
        n_ff = 256; ssm_inner = 256; ssm_state = 64; ssm_groups = 4; ssm_rank = 4
        ssm_conv = 4; channels = ssm_inner + 2 * ssm_groups * ssm_state
        kvs = Pair[]
        push!(kvs, "general.architecture" => (:str, "qwen4exp"))
        push!(kvs, "qwen4exp.block_count" => (:u32, 2))
        push!(kvs, "qwen4exp.context_length" => (:u32, 64))
        push!(kvs, "qwen4exp.embedding_length" => (:u32, n_embd))
        push!(kvs, "qwen4exp.feed_forward_length" => (:u32, n_ff))
        push!(kvs, "qwen4exp.attention.head_count" => (:u32, n_head))
        push!(kvs, "qwen4exp.attention.head_count_kv" => (:u32, n_head_kv))
        push!(kvs, "qwen4exp.attention.key_length" => (:u32, hd))
        push!(kvs, "qwen4exp.rope.dimension_count" => (:u32, hd))
        push!(kvs, "qwen4exp.attention.layer_norm_rms_epsilon" => (:f32, 1e-6))
        push!(kvs, "qwen4exp.full_attention_interval" => (:u32, 2))
        push!(kvs, "qwen4exp.ssm.inner_size" => (:u32, ssm_inner))
        push!(kvs, "qwen4exp.ssm.state_size" => (:u32, ssm_state))
        push!(kvs, "qwen4exp.ssm.group_count" => (:u32, ssm_groups))
        push!(kvs, "qwen4exp.ssm.time_step_rank" => (:u32, ssm_rank))
        push!(kvs, "qwen4exp.ssm.conv_kernel" => (:u32, ssm_conv))
        push!(kvs, "qwen4exp.hyper_connection.count" => (:u32, hc))
        push!(kvs, "qwen4exp.hyper_connection.low_rank" => (:u32, hc_rank))
        tensors = Any[]; seed = Ref(UInt32(3))
        function addt(name, dims; scale=0.1f0, bias=0.0f0)
            seed[] += UInt32(11)
            push!(tensors, (name, collect(dims), 0, lcg_values(seed[], prod(Int.(dims)); scale=scale, bias=bias)))
        end
        addq(name, cols, rows, ty, rawrow) = push!(tensors, (name, [cols, rows], Int(ty), repeat(rawrow, rows)))
        addt("token_embd.weight", [n_embd, 32]; scale=0.2)
        addt("output.weight", [n_embd, 32]; scale=0.2)
        addt("output_hc_norm.weight", [hc * n_embd]; scale=0.05, bias=1.0)
        addt("output_hc_down.weight", [hc * n_embd, hc_rank]; scale=0.05)
        addt("output_hc_up.weight", [hc_rank, hc * n_embd]; scale=0.05)
        for il in 0:1
            for site in ("hc_attn", "hc_ffn")
                addt("blk.$il.$(site)_norm.weight", [hc * n_embd]; scale=0.05, bias=1.0)
                addt("blk.$il.$(site)_down.weight", [hc * n_embd, hc_rank]; scale=0.05)
                addt("blk.$il.$(site)_up.weight", [hc_rank, hc * n_embd]; scale=0.05)
                addt("blk.$il.$(site)_inject.weight", [hc * n_embd, hc]; scale=0.05)
            end
            if il == 0
                addq("blk.$il.attn_qkv.weight", n_embd, channels, Q6K, q6raw)
                addq("blk.$il.attn_gate.weight", n_embd, ssm_inner, IQ3XXS, iqraw)
                addq("blk.$il.ssm_beta.weight", n_embd, ssm_rank, Q6K, q6raw)
                addq("blk.$il.ssm_alpha.weight", n_embd, ssm_rank, Q6K, q6raw)
                addt("blk.$il.ssm_conv1d.weight", [ssm_conv, channels]; scale=0.1)
                addt("blk.$il.ssm_dt.bias", [ssm_rank]; scale=0.1)
                addt("blk.$il.ssm_a", [ssm_rank]; scale=0.1, bias=-0.5)
                addt("blk.$il.ssm_norm.weight", [ssm_state]; scale=0.05, bias=1.0)
                addq("blk.$il.ssm_out.weight", ssm_inner, n_embd, Q6K, q6raw)
            else
                addq("blk.$il.attn_q.weight", n_embd, 2 * n_head * hd, Q6K, q6raw)
                addq("blk.$il.attn_k.weight", n_embd, n_head_kv * hd, IQ3XXS, iqraw)
                addq("blk.$il.attn_v.weight", n_embd, n_head_kv * hd, Q6K, q6raw)
                addt("blk.$il.attn_q_norm.weight", [hd]; scale=0.05, bias=1.0)
                addt("blk.$il.attn_k_norm.weight", [hd]; scale=0.05, bias=1.0)
                addq("blk.$il.attn_output.weight", n_head * hd, n_embd, Q6K, q6raw)
            end
            addt("blk.$il.ffn_gate.weight", [n_embd, n_ff]; scale=0.1)
            addt("blk.$il.ffn_up.weight", [n_embd, n_ff]; scale=0.1)
            addt("blk.$il.ffn_down.weight", [n_ff, n_embd]; scale=0.1)
        end
        write_gguf(p, kvs, tensors)
        m = InferStrata.model_load(InferStrata.open_gguf(p))
        st = State(m.cfg; kv_precision=:f16)
        a = InferStrata.step!(m, st, 1)
        gm = InferStrata.gpu_model_load(m; opts=InferStrata.parse_options(["--gpu", "--kv", "f16"]), ctx=32)
        stg = InferStrata.gpu_state_new(gm; ctx=32)
        b = InferStrata.gpu_step!(gm, stg, 1)
        @test InferStrata.argmax(a) == InferStrata.argmax(b)
        @test maximum(abs.(a .- b)) < 1e-4
        Mantle.waitidle(gm.ctxgpu.dev)
    end

    @testset "image/projector CPU feed matches GPU (M-RoPE)" begin
        # Synthetic tiny Qwen3-VL mmproj and a Qwen4 model with vision tokens.
        function build_clip(path; e=8, nh=2, nff=16, patch=4, nmerge=2, proj=64)
            nlayer = 1; nside = 2
            kvs = Pair[]
            push!(kvs, "general.architecture" => (:str, "clip"))
            push!(kvs, "general.type" => (:str, "mmproj"))
            push!(kvs, "clip.projector_type" => (:str, "qwen3vl_merger"))
            push!(kvs, "clip.vision.embedding_length" => (:u32, e))
            push!(kvs, "clip.vision.attention.head_count" => (:u32, nh))
            push!(kvs, "clip.vision.block_count" => (:u32, nlayer))
            push!(kvs, "clip.vision.feed_forward_length" => (:u32, nff))
            push!(kvs, "clip.vision.image_size" => (:u32, 32))
            push!(kvs, "clip.vision.patch_size" => (:u32, patch))
            push!(kvs, "clip.vision.spatial_merge_size" => (:u32, nmerge))
            push!(kvs, "clip.vision.projection_dim" => (:u32, proj))
            push!(kvs, "clip.vision.attention.layer_norm_epsilon" => (:f32, 1e-5))
            push!(kvs, "clip.vision.image_mean" => (:arr_f32, [0.5, 0.5, 0.5]))
            push!(kvs, "clip.vision.image_std" => (:arr_f32, [0.5, 0.5, 0.5]))
            tensors = Any[]; seed = Ref(UInt32(1))
            function addv(name, dims; scale=0.1f0, bias=0.0f0)
                seed[] += UInt32(7)
                push!(tensors, (name, collect(dims), 0, lcg_values(seed[], prod(Int.(dims)); scale=scale, bias=bias)))
            end
            addv("v.patch_embd.weight", [patch, patch, 3, e])
            addv("v.patch_embd.weight.1", [patch, patch, 3, e])
            addv("v.patch_embd.bias", [e], bias=0.0)
            addv("v.position_embd.weight", [e, nside * nside])
            for il in 0:(nlayer - 1)
                addv("v.blk.$il.ln1.weight", [e]; scale=0.05, bias=1.0)
                addv("v.blk.$il.ln1.bias", [e], bias=0.0)
                addv("v.blk.$il.ln2.weight", [e]; scale=0.05, bias=1.0)
                addv("v.blk.$il.ln2.bias", [e], bias=0.0)
                addv("v.blk.$il.attn_qkv.weight", [e, 3 * e])
                addv("v.blk.$il.attn_qkv.bias", [3 * e], bias=0.0)
                addv("v.blk.$il.attn_out.weight", [e, e])
                addv("v.blk.$il.attn_out.bias", [e], bias=0.0)
                addv("v.blk.$il.ffn_up.weight", [e, nff])
                addv("v.blk.$il.ffn_up.bias", [nff], bias=0.0)
                addv("v.blk.$il.ffn_down.weight", [nff, e])
                addv("v.blk.$il.ffn_down.bias", [e], bias=0.0)
            end
            addv("v.post_ln.weight", [e]; scale=0.05, bias=1.0)
            addv("v.post_ln.bias", [e], bias=0.0)
            addv("mm.0.weight", [e * nmerge * nmerge, e * nmerge * nmerge])
            addv("mm.0.bias", [e * nmerge * nmerge], bias=0.0)
            addv("mm.2.weight", [e * nmerge * nmerge, proj])
            addv("mm.2.bias", [proj], bias=0.0)
            write_gguf(path, kvs, tensors)
        end
        mp = tempname() * ".gguf"; build_clip(mp)
        modelp = tempname() * ".gguf"
        build_synthetic_qwen4(modelp; qsa=true, moe=true, ple=true, tokenizer=true, mrope=true)
        imgp = tempname() * ".png"
        run(`ffmpeg -y -v error -f lavfi -i color=c=blue:s=16x16 -frames:v 1 $imgp`)
        cm = InferStrata.clip_model_open(mp)
        img = InferStrata.load_image(imgp)
        rows, nx, ny = InferStrata.encode_image(cm, img)
        @test length(rows) == nx * ny && length(rows[1]) == 64
        eng = InferStrata.load_engine(InferStrata.parse_options(["--model", modelp, "--mmproj", mp, "--kv", "f32"]))
        prompt = "<|im_start|>user\n$(InferStrata.IMAGE_MARK) what?<|im_end|>\n<|im_start|>assistant\n<think></think>"
        pr = InferStrata.build_media_prompt(eng.tok, [(nx, ny)], prompt)
        lc = InferStrata.feed_prompt_cpu!(eng.m, State(eng.m.cfg; kv_precision=:f32), pr, [rows])
        engg = InferStrata.load_engine(InferStrata.parse_options(["--model", modelp, "--mmproj", mp, "--gpu", "--kv", "f32"]))
        stg = InferStrata.gpu_state_new(engg.gm; ctx=64)
        lg = InferStrata.feed_prompt_gpu!(engg.gm, stg, pr, [rows])
        @test InferStrata.argmax(lc) == InferStrata.argmax(lg)
        @test maximum(abs.(lc .- lg)) < 1e-3
        Mantle.waitidle(engg.gm.ctxgpu.dev)
    end

    @testset "generation CPU vs GPU on synthetic model" begin
        p = tempname() * ".gguf"
        build_synthetic_qwen4(p; qsa=true, moe=true, ple=true, tokenizer=true)
        engc = InferStrata.load_engine(InferStrata.parse_options(["--model", p, "--kv", "f16", "--temp", "0"]))
        rc = InferStrata.generate!(engc, "Hi"; n=5)
        engg = InferStrata.load_engine(InferStrata.parse_options(["--model", p, "--gpu", "--kv", "q8", "--temp", "0"]))
        rg = InferStrata.generate!(engg, "Hi"; n=5)
        @test rc.ids == rg.ids
        @test haskey(rc.timings, "predicted_per_second") && rc.timings["predicted_n"] == length(rc.ids)
        t = InferStrata.make_timings(engc; completion=50, cached=0, prefill_s=0.5, decode_s=0.4, prompt_n=100)
        @test t["predicted_per_second"] == 125.0 && t["prompt_per_second"] == 200.0
        Mantle.waitidle(engg.gm.ctxgpu.dev)
    end
else
    @testset "GPU unavailable (skipped GPU tests)" begin
        @test true
    end
end

end

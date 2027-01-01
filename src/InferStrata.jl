module InferStrata

using LinearAlgebra
using Mmap
using Printf
using Random
using Sockets
using JSON
using StructUtils
using BufferIO
import Mantle
import KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const, @localmem, @synchronize

include("quant.jl")
include("gguf.jl")
include("config.jl")
include("weights.jl")
include("ops.jl")
include("options.jl")
include("backend.jl")
include("tokenizer.jl")
include("chat.jl")
include("model.jl")
include("gpu_kernels.jl")
include("gpu_q8.jl")
include("cpu_kernels.jl")
include("decode_workspace.jl")
include("hybrid_workspace.jl")
export HybridWorkspace
export DecodeWorkspace, reserve_decode!
include("gpu_model.jl")
include("gpu_batch.jl")
include("vision.jl")
include("engine.jl")
include("serve.jl")

export GGUF, open_gguf, ggmltype, GgmlType, dequant_row, dequant_row!
export ModelConfig, config_from_gguf, config_from_gguf
export Model, State, Mtp, model_load, step!, step_h, prefill!, mtp_step
export Tokenizer, tokenizer_from_gguf, encode, encode_special, decode, token_id, eos_ids
export Msg, Call, Template, detect_template, render, with_effort, parse_calls, finished_calls, tool_def, msg_from_json, msgs_from_json
export Sampler, pick!, greedy_sampler, softmax!, rms_norm!
export EngineOptions, parse_options, gpu_context, gpu_model_load, gpu_state_new, gpu_reset_state!
export ClipConfig, ClipModel, clip_model_open, find_mmproj_sibling, preprocess_img, encode_image, expand_images, expand_image, Prompt, ImageSpan, feed_prompt_cpu!, feed_prompt_gpu!, smart_resize
export Engine, load_engine, generate!, generate_start!, prefill_and_decode!, decode_reply!, chat_turn!, build_media_prompt, text_only_prompt, reset_engine_state!, run_cli_serve
export GPUModel, GPUState, GPUMtp, gpu_step!, gpu_step_h!, gpu_prefill!, gpu_mtp_step!, gpu_mtp_new
export arena_apply!, pin_thread_to_core!, madvise_bytes!


function _physical_core_count()
    @static if Sys.islinux()
        try
            seen = Set{String}()
            for c in 0:255
                f = "/sys/devices/system/cpu/cpu$(c)/topology/thread_siblings_list"
                isfile(f) || break
                push!(seen, strip(read(f, String)))
            end
            return max(1, length(seen))
        catch
        end
    end
    return Sys.CPU_THREADS
end

function maybe_reexec_threads(ARGS)
    isempty(ARGS) && return nothing
    get(ENV, "INFERSTRATA_REEXEC", "0") == "1" && return nothing
    any(a -> a == "--gpu", ARGS) || return nothing
    # Determine requested thread count: explicit --threads N/-t N, else auto.
    want = "auto"
    i = 1
    while i <= length(ARGS)
        a = ARGS[i]
        if (a == "--threads" || a == "-t") && i < length(ARGS)
            want = ARGS[i + 1]
            break
        elseif startswith(a, "--threads=")
            want = a[length("--threads=")+1:end]
            break
        end
        i += 1
    end
    if want == "auto"
        Threads.nthreads() > 1 && return nothing
        want = string(min(_physical_core_count(), 10))
    else
        n = tryparse(Int, want)
        n !== nothing && Threads.nthreads() == n && return nothing
    end
    proj = try
        p = Base.active_project()
        p === nothing ? nothing : dirname(p)
    catch
        nothing
    end
    jl = Base.julia_cmd()
    args = String["--threads=" * want]
    proj !== nothing && push!(args, "--project=" * proj)
    push!(args, "-m", "InferStrata")
    append!(args, ARGS)
    argv = vcat(jl.exec, args)
    cargv = Vector{Ptr{Cstring}}(undef, length(argv) + 1)
    cstrs = Vector{Cstring}(undef, length(argv))
    for (k, sarg) in enumerate(argv)
        cstrs[k] = Base.unsafe_convert(Cstring, Base.cconvert(Cstring, sarg))
        cargv[k] = pointer(cstrs[k])
    end
    cargv[end] = C_NULL
    env = copy(ENV)
    env["INFERSTRATA_REEXEC"] = "1"
    # Replace this process (no orphaned child on close).
    try
        ccall(:setenv, Cint, (Cstring, Cstring, Cint), "INFERSTRATA_REEXEC", "1", 1)
        GC.@preserve argv cstrs cargv begin
            rc = ccall(:execv, Cint, (Cstring, Ptr{Cstring}), argv[1], cargv)
            return rc == 0 ? 0 : 1
        end
    catch
        child = Cmd(argv)
        p = run(setenv(child, env); wait=false)
        wait(p)
        return p.exitcode
    end
end

function _run_cli_cmd(cmd, opts)
    eng = load_engine(opts)
    if cmd == "generate"
        run_cli_generate(eng)
    elseif cmd == "chat"
        run_cli_chat(eng)
    else
        run_cli_bench(eng)
    end
    return 0
end

function (@main)(ARGS)
    isempty(ARGS) && (println("usage: inferstrata <generate|chat|bench|serve|info> --model MODEL.gguf [options]"); return 0)
    rc = maybe_reexec_threads(ARGS)
    rc === nothing || return rc
    cmd = ARGS[1]
    opts = parse_options(ARGS[2:end])
    if cmd == "info"
        if isempty(opts.model)
            println("InferStrata")
            return 0
        end
        g = open_gguf(opts.model; ple=isempty(opts.ple) ? nothing : opts.ple)
        c = config_from_gguf(g)
        println("architecture: ", c.arch)
        println("layers: ", c.n_layer, " nextn: ", c.n_nextn)
        println("embedding: ", c.n_embd, " heads: ", c.n_head, "/", c.n_head_kv, " head_dim: ", c.head_dim)
        println("experts: ", c.n_expert, " used: ", c.n_expert_used, " ff_exp: ", c.n_ff_exp)
        println("hc: ", c.hc_n, "/", c.hc_rank, " plex: ", c.n_embd_ple, " qsa_top_k: ", c.idx_top_k)
        println("vocab: ", c.n_vocab, " rope: ", c.n_rot, " mrope: ", c.mrope_sections)
        println("tensors: ", length(g.tensors), " files: ", length(g.files))
        return 0
    elseif cmd in ("generate", "chat", "bench")
        if opts.gpu
            backend_for(Symbol(opts.backend))
        end
        return Base.invokelatest(_run_cli_cmd, cmd, opts)
    elseif cmd == "serve"
        if opts.gpu
            backend_for(Symbol(opts.backend))
        end
        return Base.invokelatest(run_cli_serve, opts)
    else
        error("unknown command $cmd (expected generate, chat, bench, serve, info)")
    end
end


end

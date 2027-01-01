# Command-line / engine options (StructUtils keyword constructor) and SSD/PLE/arena helpers.

using StructUtils: @kwarg

@kwarg mutable struct EngineOptions
    gpu::Bool = false
    backend::String = "vulkan"
    device::Int = 0
    model::String = ""
    mmproj::String = ""
    ple::String = ""
    ple_rows::Symbol = :auto          # :auto, :ram, :disk
    ctx::Int = 4096
    kv::Symbol = :f32                # :f32, :f16, :q8, :q4, :q5, :q2
    kv_given::Bool = false
    k_mode::Union{Nothing,Symbol} = nothing
    v_mode::Union{Nothing,Symbol} = nothing
    vram_margin::Int = 512           # MB
    arena::Bool = false
    pin::Bool = false
    prefill_cpu::Bool = false
    cpu_frac::Float64 = -1.0         # <0 adaptive/off
    threads::Int = 0
    threads_given::Bool = false
    mtp::Int = 0
    mtp_given::Bool = false
    mtp_model::String = ""
    draft_model::String = ""
    spec_type::String = "none"
    temp::Union{Nothing,Float32} = nothing
    top_k::Union{Nothing,Int} = nothing
    top_p::Union{Nothing,Float32} = nothing
    min_p::Union{Nothing,Float32} = nothing
    repeat::Union{Nothing,Float32} = nothing
    last_n::Union{Nothing,Int} = nothing
    seed::UInt64 = UInt64(1)
    prompt::String = ""
    images::Vector{String} = String[]
    max_tokens::Int = 128
    chunk::Int = 4096
    chunk_dynamic::Bool = false
    chunk_given::Bool = false
    short::Int = 32
    short_given::Bool = false
    pretty::Bool = false
    graph::Bool = false
    ram_margin::Int = 512            # MB
    max_ram::Int = 0                 # MB, 0 = unlimited
    cache_ram::Int = 4096
    preserve_thinking::Bool = true
    fast_cpu::Bool = false
    no_fused::Bool = false
    jinja::Bool = false
    video::Vector{String} = String[]
    host_share::Int = 0
    tail_skip::Int = 0
    fixed_experts::Bool = false
    llama_numerics::Bool = false
    kv_stream::Bool = false
    kv_resident_mib::Int = 0
    kv_resident_mib_decode::Int = 0
    kv_host::String = ""
    verbose::Bool = false
    think::Union{Nothing,Bool} = nothing
    reasoning_effort::String = ""
    serve_addr::String = "127.0.0.1:8080"
    api_key::Union{Nothing,String} = nothing
    chat_template::String = ""
end

function parse_kv_symbol(s::String)
    if s in ("f16", "half", "fp16")
        return :f16
    elseif s in ("f32", "float", "fp32")
        return :f32
    elseif s in ("q8", "q8_0")
        return :q8
    elseif s in ("q4", "q4_0")
        return :q4
    elseif s in ("q5", "q5_0")
        return :q5
    elseif s in ("q2", "q2_k")
        return :q2
    elseif s in ("q4_0",)
        return :q4
    end
    error("unsupported --kv type \"$s\" (supported: f16, f32, q8, q5, q4, q2)")
end

function parse_options(args::Vector{String})
    o = EngineOptions()
    i = 1
    while i <= length(args)
        a = args[i]
        nextv() = begin
            i + 1 <= length(args) || error("$a needs a value")
            i += 1
            args[i]
        end
        if a == "--model" || a == "-m"
            o.model = nextv()
        elseif a == "--mmproj"
            o.mmproj = nextv()
        elseif a == "--gpu"
            o.gpu = true
        elseif a == "--backend"
            o.backend = nextv()
        elseif a == "--device"
            o.device = parse(Int, split(nextv(), ',')[1])
        elseif a == "--ctx" || a == "-c"
            o.ctx = parse(Int, nextv())
        elseif a == "--kv"
            sym = parse_kv_symbol(nextv())
            o.kv = sym; o.kv_given = true
        elseif a == "--k"
            o.k_mode = parse_kv_symbol(nextv()); o.kv_given = true
        elseif a == "--v"
            o.v_mode = parse_kv_symbol(nextv()); o.kv_given = true
        elseif a == "--vram-margin"
            s = nextv()
            firstv = split(s, ',')[1]
            o.vram_margin = parse(Int, split(firstv, ':')[end])
        elseif a == "--arena"
            o.arena = true
        elseif a == "--pin"
            o.pin = true
        elseif a == "--prefill-cpu"
            o.prefill_cpu = true
        elseif a == "--cpu-frac"
            o.cpu_frac = parse(Float64, nextv())
        elseif a == "--threads" || a == "-t"
            o.threads = parse(Int, nextv()); o.threads_given = true
        elseif a == "--mtp"
            o.mtp_given = true
            if i < length(args) && !startswith(args[i + 1], "--")
                i += 1
                o.mtp = parse(Int, args[i])
            else
                o.mtp = 1
            end
        elseif a == "--mtp-model"
            o.mtp_model = nextv()
        elseif a == "--draft-model"
            o.draft_model = nextv()
        elseif a == "--spec-type"
            o.spec_type = nextv()
        elseif a == "--temp"
            o.temp = Float32(parse(Float64, nextv()))
        elseif a == "--top-k"
            o.top_k = parse(Int, nextv())
        elseif a == "--top-p"
            o.top_p = Float32(parse(Float64, nextv()))
        elseif a == "--min-p"
            o.min_p = Float32(parse(Float64, nextv()))
        elseif a == "--repeat-penalty"
            o.repeat = Float32(parse(Float64, nextv()))
        elseif a == "--repeat-last-n"
            o.last_n = parse(Int, nextv())
        elseif a == "--seed"
            o.seed = parse(UInt64, nextv())
        elseif a == "--image"
            push!(o.images, nextv())
        elseif a == "--video"
            error("--video is not implemented in this Julia port")
        elseif a == "--prompt" || a == "-p"
            o.prompt = nextv()
        elseif a == "--max-tokens" || a == "-n"
            o.max_tokens = parse(Int, nextv())
        elseif a == "--chunk"
            s = nextv()
            o.chunk_given = true
            if s == "dynamic"
                o.chunk_dynamic = true
                o.chunk = 0
            else
                o.chunk_dynamic = false
                o.chunk = parse(Int, s)
            end
        elseif a == "--short"
            o.short = parse(Int, nextv()); o.short_given = true
        elseif a == "--pretty"
            o.pretty = true
        elseif a == "--graph"
            o.graph = true
        elseif a == "--ram-margin"
            o.ram_margin = parse(Int, nextv())
        elseif a == "--max-ram"
            o.max_ram = parse(Int, nextv())
        elseif a == "--cache-ram"
            o.cache_ram = parse(Int, nextv())
        elseif a == "--preserve-thinking"
            if i < length(args) && !startswith(args[i + 1], "--")
                i += 1
                o.preserve_thinking = !(args[i] in ("false", "0", "off"))
            else
                o.preserve_thinking = true
            end
        elseif a == "--fast-cpu"
            o.fast_cpu = true
        elseif a == "--no-fused"
            o.no_fused = true
        elseif a == "--jinja"
            o.jinja = true
        elseif a == "--video"
            push!(o.video, nextv())
        elseif a == "--host-share"
            o.host_share = parse(Int, nextv())
        elseif a == "--tail-skip"
            o.tail_skip = parse(Int, nextv())
        elseif a == "--fixed-experts"
            o.fixed_experts = true
        elseif a == "--llama-numerics"
            o.llama_numerics = true
        elseif a == "--kv-stream"
            o.kv_stream = true
        elseif a == "--kv-resident-mib"
            o.kv_resident_mib = parse(Int, nextv())
            o.kv_stream = true
        elseif a == "--kv-resident-mib-decode"
            o.kv_resident_mib_decode = parse(Int, nextv())
            o.kv_stream = true
        elseif a == "--kv-stream-mtp"
            o.kv_stream = true
        elseif a == "--kv-host"
            o.kv_host = nextv()
        elseif a == "--ple"
            o.ple = nextv()
        elseif a == "--ple-rows"
            s = nextv()
            s in ("auto", "ram", "disk") || error("--ple-rows: expected auto, ram or disk, got \"$s\"")
            o.ple_rows = Symbol(s)
        elseif a == "--think"
            s = nextv()
            o.think = !(s in ("false", "0", "off"))
        elseif a == "--reasoning-effort"
            o.reasoning_effort = nextv()
        elseif a == "--chat-template"
            o.chat_template = nextv()
        elseif a == "--addr"
            o.serve_addr = nextv()
        elseif a == "--api-key"
            v = nextv()
            isempty(v) && error("empty API key")
            o.api_key = v
        elseif a == "--verbose"
            o.verbose = true
        elseif startswith(a, "--") && occursin('=', a)
            k, v = split(a, '='; limit = 2)
            # Re-route --key=value through the same parser.
            sub = parse_options([String(k), String(v)])
            merge_options!(o, sub)
        else
            error("unknown argument: $a")
        end
        i += 1
    end
    return o
end

function merge_options!(o::EngineOptions, p::EngineOptions)
    # Values explicitly changed in p override o; for simplicity copy every field from p that differs from default.
    d = EngineOptions()
    for f in fieldnames(EngineOptions)
        v = getfield(p, f)
        dv = getfield(d, f)
        if v != dv
            setfield!(o, f, v)
        end
    end
    return o
end

# --- Linux memory helpers for --arena / --pin ---
function available_ram_bytes()
    try
        for line in eachline("/proc/meminfo")
            if startswith(line, "MemAvailable:")
                kb = parse(Int, split(strip(line))[2])
                return kb * 1024
            end
        end
    catch
    end
    return 8 << 30
end

function arena_apply!(g::GGUF; spare_bytes::Int = 6 << 30)
    total = sum(length, g.files; init = 0)
    avail = available_ram_bytes()
    if avail < total + spare_bytes
        return false, total, avail
    end
    for idx in eachindex(g.files)
        # Copy the mapped file into ordinary memory, then let the mapping go.
        g.files[idx] = copy(g.files[idx])
    end
    g.meta["_arena"] = true
    return true, total, avail
end

function madvise_bytes!(arr::Vector{UInt8}, off::Int, len::Int, advice::Int)
    @static if Sys.islinux()
        page = 4096
        p = (UInt(pointer(arr)) + UInt(off) + page - 1) & ~UInt(page - 1)
        start = Int(p - UInt(pointer(arr)))
        start >= off || (start = off)
        n = len - (start - off)
        n > 0 && ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), pointer(arr) + start, n, advice)
    end
    return
end

# Pin the calling thread to the `idx`-th physical core (Linux). Best effort.
function pin_thread_to_core!(idx::Int)
    @static if Sys.islinux()
        try
            cores = String[]
            first_cpus = Int[]
            siblings = String[]
            for c in 0:255
                f = "/sys/devices/system/cpu/cpu$(c)/topology/thread_siblings_list"
                isfile(f) || break
                sib = strip(read(f, String))
                if !(sib in cores)
                    push!(cores, sib)
                    push!(first_cpus, c)
                    push!(siblings, sib)
                end
            end
            isempty(first_cpus) && return false
            # Reserve core 0 and its SMT siblings for the GPU-driving thread;
            # worker idx >= 1 goes to one logical CPU on each other physical core.
            i = idx == 0 ? 1 : (1 + mod(idx - 1, max(1, length(first_cpus) - 1)))
            cpu = first_cpus[i]
            mask = UInt64(0)
            if idx == 0
                for part in split(siblings[1], ',')
                    rng = split(part, '-')
                    lo = parse(Int, rng[1]); hi = length(rng) > 1 ? parse(Int, rng[2]) : lo
                    for c in lo:hi; mask |= UInt64(1) << c; end
                end
            else
                mask = UInt64(1) << cpu
            end
            ccall(:sched_setaffinity, Cint, (Cint, Csize_t, Ref{UInt64}), 0, sizeof(mask), mask)
            return true
        catch
        end
    end
    return false
end

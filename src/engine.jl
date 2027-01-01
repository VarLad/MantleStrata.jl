# Engine assembly, generation, chat and benchmark helpers.

mutable struct Engine
    opts::EngineOptions
    g::GGUF
    m::Model
    tok::Union{Nothing,Tokenizer}
    tpl::Template
    template_src::Union{Nothing,String}
    mmproj::Union{Nothing,ClipModel}
    gm::Union{Nothing,GPUModel}
    state::Any
    kv_precision::Symbol
    arena_applied::Bool
    last_prefill_s::Float64
    last_decode_s::Float64
    last_prompt_n::Int
    last_draft_n::Int
    last_draft_acc::Int
    last_cached_n::Int
    fed_ids::Vector{Int}
    ckpts::Vector{Any}
    cache_bytes::Int
end

# internal option with tok for sampler (avoid changing public struct)
function apply_rustingstrata_calibration!(opts::EngineOptions)
    isempty(opts.model) && return
    stem = first(splitext(basename(opts.model)))
    dir = joinpath(get(ENV, "XDG_CACHE_HOME", joinpath(get(ENV, "HOME", tempdir()), ".cache")), "rusting_strata")
    candidates = [joinpath(dir, "strata-" * stem * ".json"), joinpath(dir, "strata-" * stem * "-vulkan.json")]
    path = nothing
    for c in candidates
        isfile(c) && (path = c; break)
    end
    path === nothing && return
    try
        v = JSON.parse(read(path, String))
        getv(k) = get(v, k, nothing)
        if !opts.chunk_given
            ch = getv("chunk")
            if ch isa Real
                opts.chunk = Int(round(ch)); opts.chunk_dynamic = false
            end
        end
        if !opts.mtp_given
            m = getv("mtp")
            m isa Real && (opts.mtp = Int(round(m)))
        end
        if !opts.short_given
            sh = getv("short")
            sh isa Real && (opts.short = Int(round(sh)))
        end
        if !opts.threads_given
            th = getv("threads")
            th isa Real && (opts.threads = Int(round(th)))
        end
    catch
    end
    return
end

function warm_serve_model!(gm::GPUModel, st::GPUState, tok, opts::EngineOptions)
    get(ENV, "STRATA_WARMUP", "1") == "0" && return false
    tok === nothing && return false
    c = gm.m.cfg
    (c.n_vocab > 65536 && c.n_layer >= 16) || return false
    text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker argued with his apprentice about gears, tides and the price of brass. "
    ids = Int[]
    for tokid in encode(tok, repeat(text, 16))
        push!(ids, tokid)
        length(ids) >= min(512, gm.ctx) && break
    end
    length(ids) >= min(opts.short, 8) || return false
    t0 = time()
    gm.in_prefill = true
    try
        gpu_prefill!(gm, st, ids)
    catch e
        println(stderr, "warm-up skipped: ", sprint(showerror, e))
        return false
    finally
        gm.in_prefill = false
        gpu_reset_state!(gm, st)
        fill!(gm.expert_prompt, 0.0f0)
    end
    opts.verbose && println(stderr, "warm-up: $(length(ids)) tokens in $(round(time()-t0, digits=2)) s")
    return true
end

function warm_serve_decode!(gm::GPUModel, st::GPUState, tok, opts::EngineOptions)
    get(ENV, "STRATA_WARMUP", "1") == "0" && return false
    c = gm.m.cfg
    (c.n_vocab > 65536 && c.n_layer >= 16) || return false
    toks = Int[10, 11, 12, 13]
    try
        # Build the per-layer dense/attention Mantle graphs for the real state
        # and every (token count, position mod QSA_POOL) key used by MTP verify.
        for res in 0:3
            for T in (2, 3)
                gpu_reset_state!(gm, st)
                for i in 1:res
                    gpu_step_h!(gm, st, toks[1]; prefill = false, shortlist = true)
                end
                gpu_verify_batch!(gm, st, toks[1:T])
            end
        end
        if gm.has_mtp && st.mtp !== nothing
            gpu_reset_state!(gm, st)
            gpu_mtp_step!(gm, st.mtp, st.last_hid, toks[1]; head = true, shortlist = true)
        end
    catch e
        println(stderr, "decode warm-up skipped: ", sprint(showerror, e))
    finally
        gpu_reset_state!(gm, st)
    end
    return true
end

function load_engine(opts::EngineOptions)
    isempty(opts.model) && error("missing --model PATH")
    isfile(opts.model) || error("model file not found: $(opts.model)")
    apply_rustingstrata_calibration!(opts)
    gpu_ops = nothing
    if opts.gpu
        gpu_ops = backend_for(Symbol(opts.backend))
        Base.invokelatest(backend_functional, gpu_ops) ||
            error("GPU backend '$(opts.backend)' is not functional; rerun without --gpu for the CPU reference")
    end
    return Base.invokelatest(_load_engine_impl, opts, gpu_ops)
end

function _load_engine_impl(opts::EngineOptions, gpu_ops)
    gpu = opts.gpu
    plepath = isempty(opts.ple) ? nothing : opts.ple
    g = open_gguf(opts.model; ple=plepath)
    arena_ok = false
    if opts.arena
        ok, total, avail = arena_apply!(g)
        if ok
            arena_ok = true
            opts.verbose && println("arena: read $(round(total/2^20,digits=1)) MB into RAM")
        else
            println(stderr, "note: --arena skipped: model $(round(total/2^30,digits=1)) GiB does not fit with 6 GiB spare (available $(round(avail/2^30,digits=1)) GiB)")
        end
    end
    auxgg = nothing
    if !isempty(opts.mtp_model)
        auxgg = open_gguf(opts.mtp_model)
    end
    m = model_load(g; aux=auxgg, opts=opts)
    tok = nothing
    try
        tok = tokenizer_from_gguf(g)
    catch e
        opts.verbose && println(stderr, "tokenizer unavailable: ", sprint(showerror, e))
    end
    src = as_str(gget(g, "tokenizer.chat_template"))
    template_src = src === nothing ? nothing : String(src)
    tpl = detect_template(template_src)
    mmproj = nothing
    mmp = opts.mmproj
    if mmp == "none"
        mmproj = nothing
    elseif !isempty(mmp)
        mmproj = clip_model_open(mmp)
    else
        found = find_mmproj_sibling(opts.model)
        if found !== nothing
            mmproj = found[2]
        end
    end
    gm = nothing
    kvprec = opts.kv
    if gpu && !opts.kv_given
        kvprec = :f16
    end
    k_mode = opts.k_mode === nothing ? kvprec : opts.k_mode
    v_mode = opts.v_mode === nothing ? kvprec : opts.v_mode
    state = if gpu
        gm = gpu_model_load(m; opts=opts, ctx=opts.ctx, kv=kvprec, k_mode=k_mode, v_mode=v_mode, backend=gpu_ops)
        st = gpu_state_new(gm; ctx=opts.ctx)
        if opts.pin
            pin_thread_to_core!(0)
        end
        warm_gpu_kernels!(gm)
        # Drop temp-state graph plans/workspaces before warming on the real state.
        Base.invokelatest(backend_graph_clear!, gpu_ops)
        Base.invokelatest(backend_synchronize, gpu_ops)
        GC.gc(true)
        Base.invokelatest(backend_synchronize, gpu_ops)
        if warm_serve_model!(gm, st, tok, opts)
            # The 512-token warm prefill leaves large per-chunk workspaces in
            # batch_cache; release them before building the real decode graphs.
            gm.batch_cache = Dict{Any,Any}()
            Base.invokelatest(backend_synchronize, gpu_ops)
            GC.gc(true)
            Base.invokelatest(backend_synchronize, gpu_ops)
            warm_serve_decode!(gm, st, tok, opts)
        end
        st
    else
        State(m.cfg; kv_precision=kvprec)
    end
    return Engine(opts, g, m, tok, tpl, template_src, mmproj, gm, state, kvprec, arena_ok, 0.0, 0.0, 0, 0, 0, 0, Int[], Any[], 0)
end

struct EngineCheckpoint
    tokens::Vector{Int}
    logits::Union{Nothing,Vector{Float32}}
    layers::Vector{Any}
    pos::Int
    rope_pos::Vector{Int}
    ple_hist::Any
    ple_prev::Vector{Int}
    last_hid::Any
    mtp::Any
    bytes::Int
end

function gpu_state_to_host!(gm::GPUModel, st::GPUState)
    c = gm.m.cfg
    layers = Any[]
    nbytes = 0
    for (idx, l) in enumerate(st.layers)
        if l isa GpuRecurrentState
            cv = Array(l.conv); sv = Array(l.s)
            push!(layers, (kind = :delta, conv = cv, s = sv))
            nbytes += sizeof(cv) + sizeof(sv)
        else
            qs = (c.idx_top_k > 0 && length(l.pool) > 1) ? Array(l.pool) : nothing
            push!(layers, (kind = :attn, pool = qs))
            qs === nothing || (nbytes += sizeof(qs))
        end
    end
    ph = (c.n_embd_ple > 0) ? Array(st.ple_hist) : nothing
    ph === nothing || (nbytes += sizeof(ph))
    lh = Array(st.last_hid)
    nbytes += sizeof(lh)
    mtp = nothing
    if st.mtp !== nothing
        ms = st.mtp
        kvk = Array(ms.kv.k); kvv = Array(ms.kv.v)
        pend_hids = Any[]
        for h in ms.pend_hids
            push!(pend_hids, Array(h))
        end
        mtp = (pos = ms.pos, pend = copy(ms.pend), pend_hids = pend_hids,
               adapt_window = ms.adapt_window, adapt_skip = ms.adapt_skip,
               k = kvk, v = kvv)
        nbytes += sizeof(kvk) + sizeof(kvv) + sum(h -> sizeof(h), pend_hids; init = 0)
    end
    return (layers = layers, pos = st.pos, rope_pos = copy(st.rope_pos), ple_hist = ph,
            ple_prev = copy(st.ple_prev), last_hid = lh, mtp = mtp, bytes = nbytes)
end

function host_to_gpu_state!(gm::GPUModel, st::GPUState, snap)
    c = gm.m.cfg
    dev = gm.ctxgpu.dev
    for (idx, l) in enumerate(st.layers)
        sl = snap.layers[idx]
        if l isa GpuRecurrentState
            copyto!(l.conv, 1, sl.conv, 1, length(l.conv))
            copyto!(l.s, 1, sl.s, 1, length(l.s))
        elseif hasproperty(sl, :pool_slice) && sl.pool_slice !== nothing
            copyto!(l.pool, sl.poff + 1, Array(sl.pool_slice), 1, sl.plen)
        elseif sl.pool !== nothing && length(l.pool) == length(sl.pool)
            copyto!(l.pool, 1, sl.pool, 1, length(sl.pool))
        end
    end
    if snap.ple_hist !== nothing
        if length(st.ple_hist) != length(snap.ple_hist)
            st.ple_hist = Mantle.devicearray(dev, snap.ple_hist)
        else
            copyto!(st.ple_hist, 1, snap.ple_hist, 1, length(st.ple_hist))
        end
    end
    if length(st.last_hid) != length(snap.last_hid)
        st.last_hid = Mantle.devicearray(dev, snap.last_hid)
    else
        copyto!(st.last_hid, 1, snap.last_hid, 1, length(st.last_hid))
    end
    st.pos = snap.pos
    st.rope_pos = copy(snap.rope_pos)
    st.ple_prev = copy(snap.ple_prev)
    if st.mtp !== nothing
        if snap.mtp !== nothing
            sm = snap.mtp; ms = st.mtp
            copyto!(ms.kv.k, 1, sm.k, 1, length(ms.kv.k))
            copyto!(ms.kv.v, 1, sm.v, 1, length(ms.kv.v))
            ms.pos = sm.pos
            ms.pend = copy(sm.pend)
            ms.pend_hids = Any[Mantle.devicearray(dev, h) for h in sm.pend_hids]
            ms.adapt_window = sm.adapt_window
            ms.adapt_skip = sm.adapt_skip
        else
            # No MTP snapshot: empty its KV/position; drafts remain lossless via verify.
            ms = st.mtp
            zero_kernel!(dev, 256)(ms.kv.k, length(ms.kv.k); ndrange = length(ms.kv.k))
            zero_kernel!(dev, 256)(ms.kv.v, length(ms.kv.v); ndrange = length(ms.kv.v))
            ms.pos = 0; empty!(ms.pend); empty!(ms.pend_hids)
            ms.adapt_window = 0; ms.adapt_skip = 0
        end
    end
    return
end

function save_checkpoint!(eng::Engine, tokens::Vector{Int}, logits)
    (eng.gm === nothing || eng.opts.cache_ram <= 0) && return
    eng.state isa GPUState || return
    snap = gpu_state_to_host!(eng.gm, eng.state)
    cc = EngineCheckpoint(copy(tokens), logits === nothing ? nothing : copy(logits),
                          snap.layers, snap.pos, snap.rope_pos, snap.ple_hist,
                          snap.ple_prev, snap.last_hid, snap.mtp, snap.bytes)
    push!(eng.ckpts, cc)
    eng.cache_bytes += cc.bytes
    cap = eng.opts.cache_ram * 1024 * 1024
    while !isempty(eng.ckpts) && (eng.cache_bytes > cap || length(eng.ckpts) > 12)
        old = popfirst!(eng.ckpts)
        eng.cache_bytes -= old.bytes
    end
    return
end

function checkpoint_prefix_match(ck::EngineCheckpoint, keys::Vector{Int})
    n = length(ck.tokens)
    n <= length(keys) || return false
    for i in 1:n
        ck.tokens[i] == keys[i] || return false
    end
    return true
end

function prune_checkpoints!(eng::Engine)
    isempty(eng.ckpts) && return
    keep = Any[]
    total = 0
    for cc in eng.ckpts
        if checkpoint_prefix_match(cc, eng.fed_ids)
            push!(keep, cc); total += cc.bytes
        end
    end
    eng.ckpts = keep
    eng.cache_bytes = total
    return
end

function reset_engine_state!(eng::Engine)
    eng.last_draft_n = 0
    eng.last_draft_acc = 0
    eng.last_cached_n = 0
    empty!(eng.fed_ids)
    empty!(eng.ckpts)
    eng.cache_bytes = 0
    if eng.gm === nothing
        eng.state = State(eng.m.cfg; kv_precision=eng.kv_precision)
    else
        eng.state isa GPUState || (eng.state = gpu_state_new(eng.gm; ctx=eng.opts.ctx))
        gpu_reset_state!(eng.gm, eng.state)
    end
    return eng
end

"""llama-server-compatible timings block."""
function make_timings(eng::Engine; completion::Int=0, cached::Int=eng.last_cached_n,
                      prefill_s::Float64=eng.last_prefill_s, decode_s::Float64=eng.last_decode_s,
                      prompt_n::Int=eng.last_prompt_n, drafts=nothing)
    pn = max(prompt_n - cached, 0)
    prefill_ms = max(prefill_s, 0.0) * 1e3
    decode_ms = max(decode_s, 0.0) * 1e3
    per_token_ms(ms, n) = n == 0 ? 0.0 : ms / n
    per_second(ms, n) = ms > 0.0 ? n * 1e3 / ms : 0.0
    t = Dict{String,Any}(
        "prompt_n" => pn,
        "prompt_ms" => prefill_ms,
        "prompt_per_token_ms" => per_token_ms(prefill_ms, pn),
        "prompt_per_second" => per_second(prefill_ms, pn),
        "predicted_n" => completion,
        "predicted_ms" => decode_ms,
        "predicted_per_token_ms" => per_token_ms(decode_ms, completion),
        "predicted_per_second" => per_second(decode_ms, completion),
        "cache_n" => cached,
    )
    if drafts === nothing && eng.last_draft_n > 0
        drafts = (eng.last_draft_n, eng.last_draft_acc)
    end
    if drafts !== nothing
        proposed, accepted = drafts
        t["draft_n"] = proposed
        t["draft_n_accepted"] = accepted
    end
    return t
end

function print_speed_report(eng::Engine, completion::Int; io::IO=stderr)
    t = make_timings(eng; completion=completion)
    pp = t["prompt_per_second"]
    tp = t["predicted_per_second"]
    println(io, "pp $(t["prompt_n"]): prefill $(round(pp, digits=1)) tok/s | tg $(completion): decode $(round(tp, digits=1)) tok/s")
    return t
end

function build_media_prompt(tok::Tokenizer, grids::Vector{Tuple{Int,Int}}, prompt::String)
    start = token_id(tok, "<|vision_start|>"); start === nothing && error("tokenizer has no <|vision_start|>")
    ending = token_id(tok, "<|vision_end|>"); ending === nothing && error("tokenizer has no <|vision_end|>")
    pad = token_id(tok, "<|image_pad|>"); pad === nothing && error("tokenizer has no <|image_pad|>")
    tokens = "<|vision_start|><|image_pad|><|vision_end|>"
    mark = occursin(IMAGE_MARK, prompt) ? IMAGE_MARK : "<image>"
    n_mark = isempty(grids) ? 0 : count(mark, prompt)
    ids = Int[]
    if n_mark == 0
        for g in grids
            append!(ids, encode(tok, tokens))
        end
        append!(ids, encode(tok, prompt))
    else
        n_mark == length(grids) || error("prompt has $n_mark $mark placeholder(s) for $(length(grids)) image(s)")
        parts = split(prompt, mark)
        for (i, part) in enumerate(parts)
            if i > 1
                append!(ids, encode(tok, tokens))
            end
            append!(ids, encode(tok, String(part)))
        end
    end
    return expand_images(ids, start, ending, pad, grids)
end

function text_only_prompt(ids::Vector{Int})
    pos = [Int[i - 1, i - 1, i - 1, i - 1] for i in eachindex(ids)]
    return Prompt(ids, pos, ImageSpan[], length(ids))
end

function make_sampler(eng::Engine, tok)
    g = eng.g; opts = eng.opts
    meta_f32(k) = begin
        v = gget(g, "general.sampling.$k"); v === nothing ? nothing : as_f32(v)
    end
    meta_int(k) = begin
        v = gget(g, "general.sampling.$k"); v === nothing ? nothing :
            (as_u64(v) === nothing ? nothing : Int(as_u64(v)))
    end
    temp = opts.temp !== nothing ? opts.temp : something(meta_f32("temp"), 0.0f0)
    top_k = opts.top_k !== nothing ? opts.top_k : something(meta_int("top_k"), 0)
    top_p = opts.top_p !== nothing ? opts.top_p : something(meta_f32("top_p"), 1.0f0)
    min_p = opts.min_p !== nothing ? opts.min_p : something(meta_f32("min_p"), 0.0f0)
    rep = opts.repeat !== nothing ? opts.repeat : something(meta_f32("penalty_repeat"), 1.0f0)
    last_n = opts.last_n !== nothing ? opts.last_n : something(meta_int("penalty_last_n"), 64)
    tags = nothing
    if tok !== nothing
        a = token_id(tok, "<tool_call>"); b = token_id(tok, "</tool_call>")
        (a !== nothing && b !== nothing) && (tags = (a, b))
    end
    return Sampler(temp=temp, top_k=top_k, top_p=top_p, min_p=min_p, repeat=rep, last_n=last_n,
                   rng=opts.seed, tool_tags=tags)
end

# Core decode loop after logits from the final prompt token. Returns generated ids and text.
function decode_reply!(eng::Engine, logits::AbstractVector{Float32}, n::Int; sampler=nothing, on_text=nothing)
    tok = eng.tok
    tok === nothing && error("tokenizer required for decoding")
    smp = sampler === nothing ? make_sampler(eng, tok) : sampler
    eos = eos_ids(tok)
    # Reserve once for this response. Streaming text still owns its strings.
    reserve = clamp(n, 0, 65536)
    sizehint!(smp.hist, length(smp.hist) + reserve)
    out = sizehint!(Int[], reserve)
    sent = 0
    t0 = time()
    emit! = function (t::Int)
        push!(out, t)
        on_text === nothing && return
        piece = decode(tok, out)
        if !endswith(piece, "�")
            if sent < ncodeunits(piece)
                delta = piece[sent+1:end]
                sent = ncodeunits(piece)
                if on_text !== nothing
                    on_text(delta)
                end
            end
        end
        return
    end
    fed_new = sizehint!(Int[], reserve)
    use_spec = eng.gm !== nothing && eng.opts.mtp > 0 && eng.gm.has_mtp &&
               eng.state isa GPUState && eng.state.mtp !== nothing
    if use_spec
        t = pick!(smp, logits)
        while true
            (t in eos) && break
            emit!(t)
            length(out) >= n && break
            st = eng.state
            remaining = n - length(out)
            k = min(eng.opts.mtp, remaining, max(0, eng.opts.ctx - st.pos - 1))
            if k > 0
                push!(fed_new, t)
                _d0 = time()
                accepted, nx, proposed, nacc = gpu_spec_step!(eng.gm, st, smp, t, st.last_hid, k)
                get(ENV, "STRATA_PROF_DEC", "0") == "1" && println(stderr, "specstep k=$k dt=", round(time()-_d0,digits=3), " acc=", nacc, "/", proposed, " got=", length(accepted))
                append!(fed_new, accepted)
                eng.last_draft_n += proposed
                eng.last_draft_acc += nacc
                stopped = false
                for d in accepted
                    if d in eos
                        stopped = true
                        break
                    end
                    emit!(d)
                    if length(out) >= n
                        stopped = true
                        break
                    end
                end
                stopped && break
                t = nx
            else
                push!(fed_new, t)
                logits2, r = gpu_step_h!(eng.gm, st, t; prefill=false, shortlist=(smp.temp <= 0.0f0))
                st.last_hid = r
                t = pick!(smp, logits2)
            end
        end
    else
        for step in 1:n
            t = pick!(smp, logits)
            (t in eos) && break
            emit!(t)
            push!(fed_new, t)
            logits = if eng.gm === nothing
                decode_token!(eng.m, eng.state, t)
            else
                gpu_step!(eng.gm, eng.state, t; shortlist=(smp.temp <= 0.0f0))
            end
        end
    end
    if !isempty(fed_new)
        append!(eng.fed_ids, fed_new)
    end
    if eng.gm !== nothing && eng.opts.cache_ram > 0 && eng.state isa GPUState
        # Save state after the processed prefix; if exact prompt continuation ends here,
        # there are no logits unless the loop computed them, so store nothing.
        prune_checkpoints!(eng)
        save_checkpoint!(eng, copy(eng.fed_ids), nothing)
    end
    full = decode(tok, out)
    if sent < ncodeunits(full) && on_text !== nothing
        on_text(full[sent+1:end])
    end
    eng.last_decode_s = time() - t0
    return out, full
end

function prepare_prompt_logits!(eng::Engine, prompt_text::String; images::Vector{String}=String[])
    tok = eng.tok
    tok === nothing && error("tokenizer missing from this GGUF")
    embs = Vector{Vector{Float32}}[]
    grids = Tuple{Int,Int}[]
    if !isempty(images)
        eng.mmproj === nothing && error("image input requires a projector (--mmproj PATH)")
        for src in images
            img = load_image(src)
            rows, nx, ny = encode_image(eng.mmproj, img)
            push!(embs, rows)
            push!(grids, (nx, ny))
        end
        pr = build_media_prompt(tok, grids, prompt_text)
    else
        ids = encode(tok, prompt_text)
        pr = text_only_prompt(ids)
    end
    eng.last_prompt_n = length(pr.ids)
    # Conversation-state cache (text prompts with a common token prefix).
    if eng.gm !== nothing && isempty(embs) && eng.opts.cache_ram > 0 && eng.state isa GPUState
        best = nothing
        for cc in eng.ckpts
            if checkpoint_prefix_match(cc, pr.ids)
                if best === nothing || length(cc.tokens) > length(best.tokens)
                    best = cc
                end
            end
        end
        suffix = best === nothing ? Int[] : pr.ids[(best.pos + 1):end]
        if best !== nothing && best.pos <= length(pr.ids) && !(isempty(suffix) && best.logits === nothing)
            host_to_gpu_state!(eng.gm, eng.state, best)
            eng.fed_ids = copy(best.tokens)
            eng.last_cached_n = best.pos
            prune_checkpoints!(eng)
            logits = if isempty(suffix)
                copy(best.logits)
            else
                gpu_prefill!(eng.gm, eng.state, suffix)
            end
            if !isempty(suffix)
                append!(eng.fed_ids, suffix)
                save_checkpoint!(eng, eng.fed_ids, logits)
            end
            return logits
        end
    end
    reset_engine_state!(eng)
    if eng.gm === nothing
        logits = feed_prompt_cpu!(eng.m, eng.state, pr, embs)
    else
        logits = feed_prompt_gpu!(eng.gm, eng.state, pr, embs)
    end
    eng.fed_ids = copy(pr.ids)
    save_checkpoint!(eng, pr.ids, logits)
    return logits
end

function generate_start!(eng::Engine, prompt_text::String; images::Vector{String}=String[])
    t0 = time()
    logits = prepare_prompt_logits!(eng, prompt_text; images=images)
    eng.last_prefill_s = time() - t0
    return logits
end

function generate!(eng::Engine, prompt_text::String; n::Int=eng.opts.max_tokens,
                   images::Vector{String}=String[], on_text=nothing, tools=Any[])
    logits = generate_start!(eng, prompt_text; images=images)
    ids, text = decode_reply!(eng, logits, n; on_text=on_text)
    calls = nothing
    if !isempty(tools) && eng.tok !== nothing
        parsed = parse_calls(eng.tpl, text, tools)
        if parsed !== nothing
            calls = parsed
        else
            fin = finished_calls(eng.tpl, text, tools)
            fin !== nothing && (calls = fin)
        end
    end
    if eng.gm !== nothing
        save_expert_profile!(eng.gm)
    end
    timings = make_timings(eng; completion=length(ids))
    return (ids=ids, text=text, calls=calls, timings=timings)
end

function render_chat_prompt(eng::Engine, msgs::Vector{Msg}, tools; think::Bool=true, preserve::Bool=false)
    eng.tok === nothing && error("tokenizer missing from GGUF")
    return render(eng.tpl, msgs, tools; think=think, preserve=preserve, generate=true)
end

function chat_turn!(eng::Engine, msgs::Vector{Msg}, tools=Any[]; on_text=nothing)
    think = eng.opts.think === nothing ? true : eng.opts.think
    effort = isempty(eng.opts.reasoning_effort) ? nothing : eng.opts.reasoning_effort
    tpl, th = with_effort(eng.tpl, effort, think)
    think_eff = th === nothing ? think : th
    prompt = render(tpl, msgs, tools; think=think_eff, preserve=eng.opts.preserve_thinking, generate=true)
    images = String[]
    for m in msgs
        append!(images, m.images)
    end
    return generate!(eng, prompt; images=images, on_text=on_text, tools=tools)
end

function run_cli_generate(eng::Engine)
    opts = eng.opts
    prompt = opts.prompt
    ontext = (s) -> print(stdout, s)
    res = generate!(eng, prompt; n=opts.max_tokens, images=opts.images, on_text=ontext)
    println()
    print_speed_report(eng, length(res.ids); io=stderr)
    return res
end

function run_cli_chat(eng::Engine)
    opts = eng.opts
    if isempty(opts.prompt)
        msgs = Msg[]
        println("InferStrata chat (Qwen4). Type /exit to quit.")
        first = true
        while true
            print(stdout, "> "); flush(stdout)
            line = try readline() catch; "" end
            isempty(line) && eof(stdin) && break
            line == "/exit" && break
            imgs = first ? copy(opts.images) : String[]
            first = false
            push!(msgs, Msg("user", line, nothing, Call[], imgs, nothing))
            res = chat_turn!(eng, msgs; on_text = s -> print(stdout, s))
            println()
            print_speed_report(eng, length(res.ids); io=stderr)
            push!(msgs, Msg("assistant", res.text))
        end
    else
        msgs = [Msg("user", opts.prompt, nothing, Call[], copy(opts.images), nothing)]
        res = chat_turn!(eng, msgs; on_text = s -> print(stdout, s))
        println()
        print_speed_report(eng, length(res.ids); io=stderr)
        return res
    end
end

function run_cli_bench(eng::Engine)
    tok = eng.tok
    tok === nothing && error("tokenizer missing")
    prompt = isempty(eng.opts.prompt) ? "The capital of France is" : eng.opts.prompt
    ids = encode(tok, prompt)
    # prefill timing
    reset_engine_state!(eng)
    t0 = time()
    logits = eng.gm === nothing ? prefill!(eng.m, eng.state, ids) : gpu_prefill!(eng.gm, eng.state, ids)
    tpf = time() - t0
    ngen = eng.opts.max_tokens
    smp = make_sampler(eng, tok)
    t1 = time()
    generated = 0
    for _ in 1:ngen
        t = pick!(smp, logits)
        generated += 1
        (t in eos_ids(tok)) && break
        logits = eng.gm === nothing ? decode_token!(eng.m, eng.state, t) : gpu_step!(eng.gm, eng.state, t)
    end
    tdec = time() - t1
    pp = length(ids) / max(tpf, 1e-9)
    tg = generated / max(tdec, 1e-9)
    println("pp $(rpad(length(ids), 6)): prefill $(round(pp, digits=1)) tok/s | tg $(generated): decode $(round(tg, digits=1)) tok/s")
    println("prefill: $(length(ids)) tokens in $(round(tpf, digits=3)) s | decode: $generated tokens in $(round(tdec, digits=3)) s")
    return nothing
end

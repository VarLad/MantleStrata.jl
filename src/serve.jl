# OpenAI-compatible HTTP server using HTTP.jl.

using HTTP

const SERVE_LOCK = ReentrantLock()

json_response(body; status::Int=200, headers=Pair{String,String}[]) =
    HTTP.Response(status, vcat(["Content-Type" => "application/json", "Access-Control-Allow-Origin" => "*"], headers), JSON.json(body))

error_response(status::Int, msg::String) =
    json_response((; error=(message=msg, type="invalid_request_error")) ; status=status)

function route_path(req::HTTP.Request)
    t = String(req.target)
    return String(split(t, '?')[1])
end

function req_body_json(req::HTTP.Request)
    b = req.body isa AbstractVector ? String(copy(req.body)) : String(req.body)
    isempty(strip(b)) && return JSON.Object{String,Any}()
    return JSON.parse(b)
end

function consttime_eq(a::String, b::String)
    length(a) == length(b) || return false
    r = UInt8(0)
    @inbounds for i in eachindex(a)
        r |= codeunit(a, i) ⊻ codeunit(b, i)
    end
    return r == 0
end

"""Check --api-key against `Authorization: Bearer <key>` or `x-api-key: <key>`."""
function api_key_ok(req::HTTP.Request, key::Union{Nothing,String})
    key === nothing && return true
    h = HTTP.header(req, "Authorization", "")
    if startswith(h, "Bearer ")
        consttime_eq(h[8:end], key) && return true
    end
    xk = HTTP.header(req, "x-api-key", "")
    return !isempty(xk) && consttime_eq(String(xk), key)
end

function serve_tokenize(req::HTTP.Request, eng::Engine)
    eng.tok === nothing && return error_response(400, "no tokenizer")
    body = req_body_json(req)
    content = jget(body, "content")
    content isa AbstractString || return error_response(400, "content must be a string")
    ids = encode(eng.tok, String(content))
    withpieces = jget(body, "with_pieces") == true
    toks = if withpieces
        Any[(id=id, text=utf8_lossy(token_bytes(eng.tok, id)),
             piece=isvalid(String, token_bytes(eng.tok, id)) ? String(token_bytes(eng.tok, id)) : JSON.Object{String,Any}())
            for id in ids]
    else
        ids
    end
    return json_response((; tokens=toks))
end

function serve_detokenize(req::HTTP.Request, eng::Engine)
    eng.tok === nothing && return error_response(400, "no tokenizer")
    body = req_body_json(req)
    toks = jget(body, "tokens")
    toks isa AbstractVector || return error_response(400, "tokens must be an array")
    ids = Int[]
    for x in toks
        (x isa Integer && x >= 0) || return error_response(400, "bad token id")
        push!(ids, Int(x))
    end
    return json_response((; content=decode(eng.tok, ids)))
end

function serve_chat_completions(req::HTTP.Request, eng::Engine, model_id::String; completions::Bool=false)
    body = req_body_json(req)
    msgs = if completions
        p = jget(body, "prompt")
        p isa AbstractString || return error_response(400, "prompt missing")
        [Msg("user", String(p))]
    else
        mv = jget(body, "messages")
        mv === nothing && return error_response(400, "messages missing")
        try
            msgs_from_json(mv)
        catch e
            return error_response(400, sprint(showerror, e))
        end
    end
    toolsj = jget(body, "tools")
    tools = Any[]
    if toolsj isa AbstractVector
        for t in toolsj
            try push!(tools, tool_def(t)) catch end
        end
    end
    stream = jget(body, "stream") == true
    max_tokens = jget(body, "max_completion_tokens")
    max_tokens === nothing && (max_tokens = jget(body, "max_tokens"))
    n = max_tokens isa Integer ? Int(max_tokens) : 128
    n = clamp(n, 1, max(1, eng.opts.ctx - length(msgs) - 16))
    smp = serve_sampler(eng, body)
    ctk = jget(body, "chat_template_kwargs")
    think = nothing
    if is_obj(ctk)
        et = jget(ctk, "enable_thinking")
        think = et isa Bool ? et : nothing
    end
    effort = jget(body, "reasoning_effort")
    effort = effort isa AbstractString ? String(effort) : (isempty(eng.opts.reasoning_effort) ? nothing : eng.opts.reasoning_effort)
    thinkbase = think === nothing ? (eng.opts.think === nothing ? true : eng.opts.think) : think
    tpl, th = with_effort(eng.tpl, effort, thinkbase)
    think_eff = th === nothing ? thinkbase : th
    preserve = eng.opts.preserve_thinking
    if is_obj(ctk)
        pt = jget(ctk, "preserve_thinking")
        pt isa Bool && (preserve = pt)
    end
    prompt = completions ? msgs[1].content : render(tpl, msgs, tools; think=think_eff, preserve=preserve, generate=true)
    ptok_est = length(encode(eng.tok, prompt))
    ptok_est < eng.opts.ctx || return error_response(400, "prompt longer than context ($(eng.opts.ctx) tokens)")
    n = min(n, max(1, eng.opts.ctx - ptok_est - 1))
    images = String[]
    for m in msgs
        append!(images, m.images)
    end
    return lock(SERVE_LOCK) do
        try
            t0 = time()
            logits = prepare_prompt_logits!(eng, prompt; images=images)
            eng.last_prefill_s = time() - t0
            if stream
                idstr = "chatcmpl-" * string(rand(UInt32))
                created = round(Int, time())
                return HTTP.sse_stream(200; headers=["Access-Control-Allow-Origin" => "*"]) do streamio
                    send_chunk(delta; finish_reason=nothing, extra=nothing) = begin
                        obj = Dict{String,Any}("id"=>idstr, "object"=>"chat.completion.chunk",
                            "created"=>created, "model"=>model_id,
                            "choices"=>[Dict{String,Any}("index"=>0, "delta"=>delta, "finish_reason"=>finish_reason)])
                        extra !== nothing && (obj["timings"] = extra)
                        write(streamio, HTTP.SSEEvent(JSON.json(obj)))
                    end
                    send_chunk(Dict("role"=>"assistant", "content"=>""))
                    ontext = s -> begin
                        isempty(s) && return
                        send_chunk(Dict("content"=>String(s)))
                    end
                    ids, text = decode_reply!(eng, logits, n; sampler=smp, on_text=ontext)
                    calls = nothing
                    if !isempty(tools)
                        parsed = parse_calls(eng.tpl, text, tools)
                        parsed === nothing && (parsed = finished_calls(eng.tpl, text, tools))
                        parsed !== nothing && (calls = parsed[2])
                    end
                    if calls !== nothing && !isempty(calls)
                        tc = Any[]
                        for (i, (name, args)) in enumerate(calls)
                            push!(tc, Dict{String,Any}("index"=>i-1, "id"=>"call_"*string(i),
                                "type"=>"function", "function"=>Dict{String,Any}("name"=>name, "arguments"=>args)))
                        end
                        send_chunk(Dict("tool_calls"=>tc))
                        finish = "tool_calls"
                    else
                        finish = length(ids) >= n ? "length" : "stop"
                    end
                    timings = make_timings(eng; completion=length(ids))
                    send_chunk(Dict(); finish_reason=finish, extra=timings)
                    print_speed_report(eng, length(ids); io=stderr)
                    pcount = length(encode(eng.tok, prompt))
                    usage = (prompt_tokens=pcount, completion_tokens=length(ids), total_tokens=pcount + length(ids))
                    write(streamio, HTTP.SSEEvent(JSON.json(Dict{String,Any}("id"=>idstr,
                        "object"=>"chat.completion.chunk", "created"=>created, "model"=>model_id,
                        "choices"=>Any[], "usage"=>usage, "timings"=>timings))))
                    write(streamio, HTTP.SSEEvent("[DONE]"))
                end
            end
            ids, text = decode_reply!(eng, logits, n; sampler=smp)
            calls_out = nothing
            if !isempty(tools)
                parsed = parse_calls(eng.tpl, text, tools)
                parsed === nothing && (parsed = finished_calls(eng.tpl, text, tools))
                if parsed !== nothing
                    calls_out = Any[]
                    for (i, (name, args)) in enumerate(parsed[2])
                        push!(calls_out, Dict{String,Any}("id"=>"call_"*string(i), "type"=>"function",
                            "function"=>Dict{String,Any}("name"=>name, "arguments"=>args)))
                    end
                end
            end
            msg = Dict{String,Any}("role"=>"assistant",
                "content"=>calls_out === nothing ? text : (isempty(text) ? nothing : text))
            calls_out !== nothing && (msg["tool_calls"] = calls_out)
            finish = calls_out !== nothing ? "tool_calls" : (length(ids) >= n ? "length" : "stop")
            timings = make_timings(eng; completion=length(ids))
            print_speed_report(eng, length(ids); io=stderr)
            pcount = length(encode(eng.tok, prompt))
            resp = Dict{String,Any}("id"=>"chatcmpl-"*string(rand(UInt32)),
                "object"=> completions ? "text_completion" : "chat.completion",
                "created"=>round(Int, time()), "model"=>model_id,
                "choices"=>[Dict{String,Any}("index"=>0,
                    completions ? "text"=>text : "message"=>msg,
                    "finish_reason"=>finish)],
                "usage"=>(prompt_tokens=pcount, completion_tokens=length(ids), total_tokens=pcount + length(ids)),
                "timings"=>timings)
            return json_response(resp)
        catch e
            return error_response(500, sprint(showerror, e))
        end
    end
end

# Request-level sampler helper (same defaults as engine sampler but request fields override).
function serve_sampler(eng::Engine, body)
    smp = make_sampler(eng, eng.tok)
    t = jget(body, "temperature"); t === nothing || (smp.temp = Float32(t))
    tk = jget(body, "top_k"); tk === nothing || (smp.top_k = Int(tk))
    tp = jget(body, "top_p"); tp === nothing || (smp.top_p = Float32(tp))
    mp = jget(body, "min_p"); mp === nothing || (smp.min_p = Float32(mp))
    pp = jget(body, "presence_penalty"); pp === nothing || (smp.presence = Float32(pp))
    fp = jget(body, "frequency_penalty"); fp === nothing || (smp.frequency = Float32(fp))
    rp = jget(body, "repeat_penalty"); rp === nothing || (smp.repeat = Float32(rp))
    ln = jget(body, "penalty_last_n"); ln === nothing || (smp.last_n = Int(ln))
    sd = jget(body, "seed"); sd === nothing || (smp.rng = UInt64(sd))
    return smp
end

function run_cli_serve(opts::EngineOptions)
    api_key = opts.api_key
    if api_key === nothing
        envk = get(ENV, "STRATA_API_KEY", "")
        isempty(envk) || (api_key = envk)
    end
    opts.api_key = api_key
    eng = load_engine(opts)
    hostport = split(opts.serve_addr, ':')
    host = length(hostport) >= 2 ? hostport[end-1] : "127.0.0.1"
    port = parse(Int, hostport[end])
    model_id = basename(opts.model)
    handler = function (req::HTTP.Request)
        path = route_path(req)
        if req.method == "OPTIONS"
            return HTTP.Response(204, ["Access-Control-Allow-Origin" => "*",
                "Access-Control-Allow-Methods" => "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers" => "Content-Type, Authorization, x-api-key"])
        elseif !api_key_ok(req, api_key)
            return json_response((; error=(message="missing or wrong API key", type="invalid_api_key")); status=401)
        elseif req.method == "GET" && (path == "/health" || path == "/healthz")
            return json_response((; status="ok"))
        elseif req.method == "GET" && path == "/v1/models"
            return json_response((; object="list", data=[(id=model_id, object="model", created=0, owned_by="inferstrata")]))
        elseif req.method == "POST" && path == "/v1/chat/completions"
            return serve_chat_completions(req, eng, model_id; completions=false)
        elseif req.method == "POST" && path == "/v1/completions"
            return serve_chat_completions(req, eng, model_id; completions=true)
        elseif req.method == "POST" && path == "/tokenize"
            return serve_tokenize(req, eng)
        elseif req.method == "POST" && path == "/detokenize"
            return serve_detokenize(req, eng)
        else
            return error_response(404, "not found")
        end
    end
    println(stderr, "InferStrata server listening on http://$host:$port")
    try
        HTTP.serve(handler, host, port)
    catch e
        e isa InterruptException || rethrow()
    end
    return 0
end

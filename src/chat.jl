# Qwen4 chat template and tool-call parsing, using JSON.jl for structured values.

using JSON
using Printf

struct Call
    name::String
    args::Any
end

struct Msg
    role::String
    content::String
    reasoning::Union{Nothing,String}
    calls::Vector{Call}
    images::Vector{String}
    texts::Union{Nothing,Vector{String}}
end

Msg(role::String, content::String) = Msg(role, content, nothing, Call[], String[], nothing)

# --- ordered JSON helpers (matching Rust Json::dump / param) ---
is_obj(v) = v isa JSON.Object || v isa AbstractDict
is_arr(v) = v isa AbstractVector
is_null(v) = v === nothing
jget(v, k::String) = is_obj(v) ? get(v, k, nothing) : nothing

function json_escape(s::String)
    io = IOBuffer()
    write(io, '"')
    for c in s
        if c == '"' || c == '\\'
            write(io, '\\', c)
        elseif c == '\n'; write(io, "\\n")
        elseif c == '\r'; write(io, "\\r")
        elseif c == '\t'; write(io, "\\t")
        elseif c == '\b'; write(io, "\\b")
        elseif c == '\f'; write(io, "\\f")
        elseif Int(c) < 0x20
            write(io, "\\u", lpad(string(Int(c), base=16), 4, '0'))
        else
            write(io, c)
        end
    end
    write(io, '"')
    String(take!(io))
end

function num_text(n)
    if n isa Integer
        return string(n)
    end
    f = Float64(n)
    f == 0.0 && return signbit(f) ? "-0" : "0"
    x = floor(Int, log10(abs(f)))
    if -4 <= x < 6
        s = @sprintf("%.*f", max(0, 5 - x), f)
        occursin('.', s) && (s = rstrip(rstrip(s, '0'), '.'))
        return s
    else
        s = @sprintf("%.5e", f)
        mant, ex = split(s, 'e')
        exi = parse(Int, ex)
        occursin('.', mant) && (mant = rstrip(rstrip(mant, '0'), '.'))
        return string(mant, "e", exi < 0 ? "-" : "+", lpad(string(abs(exi)), 2, '0'))
    end
end

function jdump(v)
    io = IOBuffer()
    _jdump(io, v)
    String(take!(io))
end
function _jdump(io, v)
    if v === nothing
        write(io, "null")
    elseif v isa Bool
        write(io, v ? "true" : "false")
    elseif v isa Number
        write(io, num_text(v))
    elseif v isa AbstractString
        write(io, json_escape(String(v)))
    elseif is_arr(v)
        write(io, '[')
        for (i, x) in enumerate(v)
            i > 1 && write(io, ", ")
            _jdump(io, x)
        end
        write(io, ']')
    elseif is_obj(v)
        write(io, '{')
        for (i, (k, x)) in enumerate(pairs(v))
            i > 1 && write(io, ", ")
            write(io, json_escape(String(k)), ": ")
            _jdump(io, x)
        end
        write(io, '}')
    else
        write(io, json_escape(string(v)))
    end
end

function param_text(v)
    v isa AbstractString && return String(v)
    v isa Bool && return v ? "True" : "False"
    v === nothing && return "None"
    v isa Number && return num_text(v)
    return jdump(v)
end

# --- messages ---
const IMAGE_MARK = "\ufffc"
const VIDEO_TAG = "video\1"

function msgs_from_json(arr)
    msgs = Msg[]
    arr isa AbstractVector || error("messages must be an array")
    for m in arr
        push!(msgs, msg_from_json(m))
    end
    return msgs
end

function msg_from_json(m)
    is_obj(m) || error("message is not an object")
    role = jget(m, "role")
    role isa AbstractString || error("message without role")
    role = role == "developer" ? "system" : String(role)
    role in ("system", "user", "assistant", "tool") || error("unknown role \"$role\"")
    reason = jget(m, "reasoning_content")
    reason === nothing && (reason = jget(m, "reasoning"))
    reasoning = reason isa AbstractString ? String(reason) : nothing
    contentv = jget(m, "content")
    images = String[]
    texts = nothing
    content = if contentv isa AbstractString
        String(contentv)
    elseif contentv isa AbstractVector
        parts = String[]
        text = ""
        firstpart = true
        for p in contentv
            is_obj(p) || continue
            typ = jget(p, "type")
            ts = typ isa AbstractString ? String(typ) : ""
            piece = ""
            if ts == "text"
                t = jget(p, "text")
                piece = t isa AbstractString ? String(t) : ""
            elseif ts == "image_url"
                u = jget(p, "image_url")
                url = u isa AbstractString ? String(u) : (jget(u, "url") isa AbstractString ? String(jget(u, "url")) : "")
                isempty(url) && continue
                push!(images, url)
                piece = IMAGE_MARK
            elseif ts == "video_url" || ts == "input_video"
                v = jget(p, ts)
                data = jget(v, "data")
                url = data isa AbstractString && !isempty(data) ? String(data) :
                      (jget(v, "url") isa AbstractString ? String(jget(v, "url")) : (v isa AbstractString ? String(v) : ""))
                isempty(url) && continue
                push!(images, starts_with_any(url, ("data:", "http://", "https://")) ? VIDEO_TAG * url : VIDEO_TAG * "data:video/mp4;base64," * url)
                piece = IMAGE_MARK
            elseif ts == "image"
                src = jget(p, "source")
                url = jget(src, "url") isa AbstractString ? String(jget(src, "url")) : nothing
                if url === nothing && jget(src, "type") == "base64"
                    mt = jget(src, "media_type") isa AbstractString ? String(jget(src, "media_type")) : "image/png"
                    dat = jget(src, "data") isa AbstractString ? String(jget(src, "data")) : ""
                    url = "data:$mt;base64,$dat"
                end
                (url === nothing || isempty(url) || endswith(url, ";base64,")) && continue
                push!(images, url)
                piece = IMAGE_MARK
            else
                continue
            end
            firstpart || (text *= "\n")
            text *= piece
            push!(parts, piece isa String ? (ts == "text" ? piece : IMAGE_MARK) : "")
            firstpart = false
        end
        texts = parts
        text
    elseif contentv === nothing
        role == "assistant" || error("$role message without content")
        ""
    else
        error("bad content")
    end
    for u in images
        u2 = startswith(u, VIDEO_TAG) ? u[length(VIDEO_TAG)+1:end] : u
        starts_with_any(u2, ("data:", "http://", "https://")) ||
            error("image source \"$u\" is not a data: or http(s) URL")
    end
    calls = Call[]
    tc = jget(m, "tool_calls")
    if tc !== nothing
        tc isa AbstractVector || error("tool_calls must be an array on an assistant message")
        role == "assistant" || error("tool_calls must be an array on an assistant message")
        for c in tc
            f = jget(c, "function")
            name = jget(f, "name")
            name isa AbstractString || error("tool call without function name")
            arg = jget(f, "arguments")
            if arg isa AbstractString
                args = JSON.parse(arg)
            elseif arg === nothing
                error("tool call without arguments")
            else
                args = arg
            end
            push!(calls, Call(String(name), args))
        end
    end
    return Msg(role, content, reasoning, calls, images, texts)
end

starts_with_any(s::String, prefs) = any(p -> startswith(s, p), prefs)

function tool_def(t)
    is_obj(t) || error("tool is not an object")
    typ = jget(t, "type")
    typ !== nothing && typ != "function" && error("tool type must be \"function\"")
    f = jget(t, "function")
    is_obj(f) || error("tool without function name")
    name = jget(f, "name")
    name isa AbstractString || error("tool without function name")
    desc = jget(f, "description")
    params = jget(f, "parameters")
    JSON.Object{String,Any}("type" => "function",
        "function" => JSON.Object{String,Any}(
            "name" => String(name),
            "description" => desc === nothing ? "" : desc,
            "parameters" => params === nothing ? JSON.Object{String,Any}() : params))
end

# --- template ---
struct Template
    kind::Symbol # :qwen4 or :xml
    effort::Union{Nothing,String}
end

function detect_template(src::Union{Nothing,String})
    src === nothing && return Template(:xml, nothing)
    if occursin("Reasoning effort is set to", src) && occursin("<think>", src) && occursin("content", src)
        return Template(:qwen4, nothing)
    end
    return Template(:xml, nothing)
end

function split_think(m::Msg, c::String)
    m.reasoning !== nothing && return (m.reasoning, c)
    occursin("</think>", c) || return ("", c)
    r = first(split(c, "</think>"))
    r = rstrip(r, '\n')
    r = last(split(r, "<think>"))
    r = lstrip(r, '\n')
    ans = last(split(c, "</think>"))
    ans = lstrip(ans, '\n')
    return (r, ans)
end

function render_qwen4(msgs::Vector{Msg}, tools, effort::Union{Nothing,String}, think::Bool,
                      preserve::Bool, generate::Bool)
    eff = effort === nothing ? (think ? "high" : "off") : effort
    think = eff != "off"
    s = "<|im_start|>system\nReasoning effort is set to $eff."
    if !isempty(tools)
        s *= "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        for t in tools
            s *= jdump(t) * "\n"
        end
        s *= "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    end
    s *= "<|im_end|>\n"
    last_user = preserve ? nothing : findlast(m -> m.role == "user", msgs)
    for (i, m) in enumerate(msgs)
        if m.role == "system" || m.role == "user"
            s *= "<|im_start|>$(m.role)\n$(m.content)<|im_end|>\n"
        elseif m.role == "assistant"
            r, c = split_think(m, m.content)
            rr = (last_user !== nothing && i < last_user) ? "" : strip(r)
            s *= "<|im_start|>assistant\n<think>$rr</think>$(strip(c))"
            for call in m.calls
                s *= "<tool_call>\n<function=$(call.name)>\n"
                if is_obj(call.args)
                    for (k, v) in pairs(call.args)
                        s *= "<parameter=$k>\n$(v isa AbstractString ? String(v) : jdump(v))\n</parameter>\n"
                    end
                end
                s *= "</function>\n</tool_call>"
            end
            s *= "<|im_end|>\n"
        elseif m.role == "tool"
            s *= "<|im_start|>tool\n$(m.content)\n<|im_end|>\n"
        end
    end
    if generate
        s *= think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>"
    end
    return s
end

function render_transcript(msgs::Vector{Msg}, tools, think::Bool, preserve::Bool, generate::Bool)
    # XML fallback (Qwen3.6-like), sufficient as a fallback for non-Qwen4 templates.
    s = ""
    for m in msgs
        if m.role == "system" || m.role == "user"
            s *= "<|im_start|>$(m.role)\n$(strip(m.content))<|im_end|>\n"
        elseif m.role == "assistant"
            r, c = split_think(m, m.content)
            if preserve
                s *= "<|im_start|>assistant\n<think>\n$(strip(r))\n</think>\n\n$(strip(c))"
            else
                s *= "<|im_start|>assistant\n$(strip(c))"
            end
            for (k, call) in enumerate(m.calls)
                s *= (k > 1 ? "\n" : (isempty(strip(c)) ? "" : "\n\n"))
                s *= "<tool_call>\n<function=$(call.name)>\n"
                if is_obj(call.args)
                    for (kk, v) in pairs(call.args)
                        s *= "<parameter=$kk>\n$(param_text(v))\n</parameter>\n"
                    end
                end
                s *= "</function>\n</tool_call>"
            end
            s *= "<|im_end|>\n"
        elseif m.role == "tool"
            s *= "<|im_start|>user\n<tool_response>\n$(strip(m.content))\n</tool_response><|im_end|>\n"
        end
    end
    generate && (s *= "<|im_start|>assistant\n" * (think ? "<think>\n" : ""))
    return s
end

function render(t::Template, msgs::Vector{Msg}, tools; think::Bool=true, preserve::Bool=false, generate::Bool=true)
    if t.kind == :qwen4
        return render_qwen4(msgs, tools, t.effort, think, preserve, generate)
    end
    return render_transcript(msgs, tools, think, preserve, generate)
end

function with_effort(t::Template, effort::Union{Nothing,String}, think::Union{Nothing,Bool})
    t.kind == :qwen4 || return (t, think)
    norm = if effort === nothing
        nothing
    elseif effort in ("xhigh", "max")
        "xhigh"
    elseif effort in ("high", "medium")
        "high"
    elseif effort in ("low", "minimal")
        "low"
    elseif effort in ("off", "none")
        "off"
    else
        nothing
    end
    if think === false
        eff = "off"
        return (Template(:qwen4, eff), false)
    elseif norm == "off"
        return (Template(:qwen4, "off"), false)
    elseif norm !== nothing
        return (Template(:qwen4, norm), true)
    elseif think === true
        return (Template(:qwen4, "high"), true)
    else
        return (Template(:qwen4, nothing), nothing)
    end
end

# --- tool call parsing ---
function valid_tool_name(name::String)
    !isempty(name) && !any(c -> isspace(c) || c == '<' || c == '>', name)
end

function find_from(text::String, from::Int, pat::String)
    # from is 1-based byte index; returns (start,end) byte indices or nothing.
    from > lastindex(text) && return nothing
    o = findnext(pat, text, from)
    o === nothing && return nothing
    e = last(o)
    return (first(o), e)
end

function parse_after_think(f::Function, text::String, open::String, close::String)
    # Skip leading think block delimited by open/close.
    trimmed = lstrip(text)
    leadoff = ncodeunits(text) - ncodeunits(trimmed)
    if startswith(trimmed, open)
        c = findfirst(close, trimmed)
        c === nothing && return nothing
        after = last(c) + 1
        return f(text, leadoff + after)
    end
    c = findfirst(close, text)
    if c !== nothing
        # Try parsing at 0 if close lies inside a tool argument.
        res = f(text, 1)
        if res !== nothing
            s, e, v = res
            if s <= first(c) && last(c) < e
                return v
            end
        end
        return f(text, last(c) + 1)
    end
    res = f(text, 1)
    return res === nothing ? nothing : res[3]
end

function xml_value(v::AbstractString, prop)
    v0 = startswith(v, '\n') ? v[2:end] : v
    v0 = endswith(v0, '\n') ? v0[1:end-1] : v0
    if jget(prop, "type") == "string"
        return v0
    end
    vs = strip(v0)
    if vs == "True"; return true
    elseif vs == "False"; return false
    elseif vs == "None"; return nothing
    end
    try
        return JSON.parse(v0)
    catch
        return v0
    end
end

function repair_json_schema(v, schema)
    kind = jget(schema, "type")
    if kind === nothing
        if jget(schema, "properties") !== nothing
            kind = "object"
        elseif jget(schema, "items") !== nothing
            kind = "array"
        end
    end
    if kind == "object" && is_obj(v)
        props = jget(schema, "properties")
        out = JSON.Object{String,Any}()
        for (k, x) in pairs(v)
            out[k] = repair_json_schema(x, jget(props, String(k)))
        end
        return out
    elseif kind == "array" && is_arr(v)
        items = jget(schema, "items")
        items === nothing && return v
        return [repair_json_schema(x, items) for x in v]
    elseif (kind == "number" || kind == "integer") && v isa AbstractString
        try
            x = JSON.parse(strip(v))
            if x isa Number && (kind == "number" || x isa Integer)
                return x
            end
        catch
        end
        return String(v)
    end
    return v
end

function tool_args_json(args::JSON.Object)
    # Reply arguments using JSON.jl (full precision), ordered by JSON.Object iteration.
    jdump(args)
end

function xml_call(inner::AbstractString, tools)
    rest = lstrip(inner)
    startswith(rest, "<function=") || return nothing
    body = rest[length("<function=")+1:end]
    gt = findfirst('>', body)
    gt === nothing && return nothing
    name = body[1:prevind(body, gt)]
    r = body[nextind(body, gt):end]
    props = nothing
    for t in tools
        f = jget(t, "function")
        if jget(f, "name") == name
            props = jget(jget(f, "parameters"), "properties")
            break
        end
    end
    args = JSON.Object{String,Any}()
    while true
        r = lstrip(r)
        if startswith(r, "</function>")
            tail = r[length("</function>")+1:end]
            isempty(strip(tail)) || return nothing
            break
        end
        (key, after, bare) = xml_param_open(r, props)
        key === nothing && return nothing
        (val, after2) = xml_param_close(after, key, bare)
        val === nothing && return nothing
        r = after2
        schema = jget(props, key)
        push!(args, key => repair_json_schema(xml_value(val, schema), schema))
    end
    return (name, jdump(args))
end

function xml_param_open(r::AbstractString, props)
    if startswith(r, "<parameter=")
        rest = r[length("<parameter=")+1:end]
        gt = findfirst('>', rest)
        gt === nothing && return (nothing, nothing, false)
        k = strip(rest[1:prevind(rest, gt)])
        isempty(k) && return (nothing, nothing, false)
        return (String(k), rest[nextind(rest, gt):end], false)
    elseif startswith(r, "<") && !startswith(r, "</")
        gt = findfirst('>', r)
        gt === nothing && return (nothing, nothing, false)
        tag = strip(r[2:prevind(r, gt)])
        if !isempty(tag) && !any(c -> isspace(c) || c == '<' || c == '=', tag) &&
           jget(props, String(tag)) !== nothing
            return (String(tag), r[nextind(r, gt):end], true)
        end
    end
    return (nothing, nothing, false)
end

function xml_param_close(x::AbstractString, key::String, bare::Bool)
    std = findfirst("</parameter>", x)
    stdpos = std === nothing ? nothing : (first(std), last(std))
    if !bare
        stdpos === nothing && return (nothing, nothing)
        return (x[1:prevind(x, stdpos[1])], x[stdpos[2]+1:end])
    end
    alt = findfirst("</$key>", x)
    altpos = alt === nothing ? nothing : (first(alt), last(alt))
    pos = if stdpos !== nothing && altpos !== nothing
        stdpos[1] <= altpos[1] ? stdpos : altpos
    elseif stdpos !== nothing
        stdpos
    elseif altpos !== nothing
        altpos
    else
        return (nothing, nothing)
    end
    return (x[1:prevind(x, pos[1])], x[pos[2]+1:end])
end

function parse_calls(t::Template, text::String, tools)
    start = findfirst("<tool_call>", text)
    start === nothing && return nothing
    rest = text[first(start):end]
    calls = Tuple{String,String}[]
    while true
        rest = lstrip(rest)
        isempty(rest) && break
        startswith(rest, "<tool_call>") || return nothing
        rest = rest[length("<tool_call>")+1:end]
        cl = findfirst("</tool_call>", rest)
        cl === nothing && return nothing
        inner = rest[1:prevind(rest, first(cl))]
        rest = rest[last(cl)+1:end]
        c = xml_call(inner, tools)
        c === nothing && return nothing
        push!(calls, c)
    end
    prefix = first(start) == firstindex(text) ? "" : text[1:prevind(text, first(start))]
    return (rstrip(prefix), calls)
end

function finished_calls(t::Template, text::String, tools)
    i = findlast("</tool_call>", text)
    i === nothing && return nothing
    return parse_calls(t, text[1:last(i)], tools)
end

# Streaming helpers matching chat.rs.
mutable struct ThinkState
    open::Bool
    lead::Bool
    start::Bool
    rlead::Bool
    buf::String
end
ThinkState(open::Bool) = ThinkState(open, false, !open, false, "")

function feed!(s::ThinkState, piece::String)
    s.buf *= piece
    if s.start
        t = lstrip(s.buf)
        if ncodeunits(t) < 7 && startswith("<think>", t)
            return ("", "")
        end
        s.start = false
        if startswith(t, "<think>")
            s.buf = t[8:end]
            s.open = true
            s.rlead = true
        end
    end
    if s.rlead
        t = lstrip(s.buf, '\n')
        if isempty(t)
            s.buf = ""
            return ("", "")
        end
        s.buf = t
        s.rlead = false
    end
    if !s.open
        b = s.buf; s.buf = ""
        return ("", answer!(s, b))
    end
    c = findfirst("</think>", s.buf)
    if c !== nothing
        s.open = false; s.lead = true
        r = rstrip(s.buf[1:prevind(s.buf, first(c))], '\n')
        rest = s.buf[last(c)+1:end]
        s.buf = ""
        a = answer!(s, rest)
        return (r, a)
    end
    tag = "</think>"
    keep = 0
    for k in 1:(length(tag)-1)
        if endswith(s.buf, tag[1:k])
            keep = max(keep, k)
        end
    end
    cut = ncodeunits(s.buf) - keep
    r = cut == 0 ? "" : s.buf[1:cut]
    s.buf = cut == 0 ? s.buf : s.buf[cut+1:end]
    return (r, "")
end

function answer!(s::ThinkState, a::String)
    s.lead || return a
    t = lstrip(a, '\n')
    s.lead = isempty(t)
    return t
end

function finish!(s::ThinkState)
    b = s.buf; s.buf = ""
    return s.open ? (b, "") : ("", answer!(s, b))
end

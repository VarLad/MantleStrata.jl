# GPT-2 style byte-level BPE tokenizer from GGUF metadata (Qwen4 / qwen35 pre-tokenizer).

const QWEN35_RE = r"(?:\u0027[sS]|\u0027[tT]|\u0027[rR][eE]|\u0027[vV][eE]|\u0027[mM]|\u0027[lL][lL]|\u0027[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
const QWEN2_RE = r"(?:\u0027[sS]|\u0027[tT]|\u0027[rR][eE]|\u0027[vV][eE]|\u0027[mM]|\u0027[lL][lL]|\u0027[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

# GPT-2 byte <-> unicode mapping.
function gpt2_byte_maps()
    printable(b) = (33 <= b <= 126) || (161 <= b <= 172) || (174 <= b <= 255)
    b2c = Vector{Char}(undef, 256)
    c2b = Dict{Char,UInt8}()
    n = 0
    for b in 0:255
        if printable(b)
            c = Char(b)
        else
            c = Char(256 + n)
            n += 1
        end
        b2c[b + 1] = c
        c2b[c] = UInt8(b)
    end
    return b2c, c2b
end
const GPT2_B2C, GPT2_C2B = gpt2_byte_maps()

function gpt2_encode_bytes(bytes::Vector{UInt8})
    io = IOBuffer()
    for b in bytes
        print(io, GPT2_B2C[Int(b) + 1])
    end
    String(take!(io))
end

function gpt2_encode_string(s::AbstractString)
    gpt2_encode_bytes(Vector{UInt8}(codeunits(s)))
end

function gpt2_token_bytes(tok::String)
    out = UInt8[]
    for c in tok
        b = get(GPT2_C2B, c, nothing)
        if b === nothing
            append!(out, Vector{UInt8}(codeunits(string(c))))
        else
            push!(out, b)
        end
    end
    out
end

function utf8_lossy(bytes::Vector{UInt8})
    isvalid(String, bytes) && return String(copy(bytes))
    # Decode with replacement characters.
    out = IOBuffer()
    i = 1
    n = length(bytes)
    while i <= n
        b = bytes[i]
        if b < 0x80
            write(out, b); i += 1
        else
            len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1
            if i + len - 1 <= n && isvalid(String, bytes[i:i+len-1])
                write(out, bytes[i:i+len-1]); i += len
            else
                write(out, "\ufffd"); i += 1
            end
        end
    end
    String(take!(out))
end

mutable struct Tokenizer
    tokens::Vector{String}
    vocab::Dict{String,Int}
    merges::Dict{Tuple{String,String},Int}
    pre::String
    ignore_merges::Bool
    special::Vector{Bool}
    special_ids::Dict{String,Int}
    special_sorted::Vector{Tuple{String,Int}}
    eos::Vector{Int}
    bos::Union{Nothing,Int}
    regex::Regex
end

function tokenizer_from_gguf(g::GGUF)
    modelv = get(g.meta, "tokenizer.ggml.model", nothing)
    modelv === nothing && error("missing tokenizer.ggml.model")
    model = as_str(modelv)
    model == "gpt2" || error("unsupported tokenizer model '$model'")
    prev = get(g.meta, "tokenizer.ggml.pre", "")
    pre = as_str(prev)
    pre === nothing && error("unsupported pre-tokenizer '$prev'")
    regex = if pre == "qwen35" || pre == "qwen4"
        QWEN35_RE
    elseif pre == "qwen2"
        QWEN2_RE
    else
        error("unsupported pre-tokenizer '$pre'")
    end
    tokensv = gget(g, "tokenizer.ggml.tokens")
    tokensv === nothing && error("missing tokenizer.ggml.tokens")
    arr = as_arr(tokensv)
    arr === nothing && error("tokenizer.ggml.tokens: not an array")
    tokens = [as_str(t) for t in arr]
    any(x -> x === nothing, tokens) && error("tokenizer.ggml.tokens: not strings")
    tokens = String[t for t in tokens]
    vocab = Dict{String,Int}(t => i - 1 for (i, t) in enumerate(tokens))
    merges = Dict{Tuple{String,String},Int}()
    mv = gget(g, "tokenizer.ggml.merges")
    rank = 0
    if mv !== nothing
        ma = as_arr(mv)
        for m in ma
            s = as_str(m)
            s === nothing && continue
            parts = split(s, ' '; limit = 2)
            length(parts) == 2 || error("bad merge")
            a = String(parts[1]); b = String(parts[2])
            if haskey(vocab, a) && haskey(vocab, b) && haskey(vocab, a * b)
                rank += 1
                merges[(a, b)] = rank
            end
        end
    end
    typesv = gget(g, "tokenizer.ggml.token_type")
    typesa = typesv === nothing ? nothing : as_arr(typesv)
    special = falses(length(tokens))
    if typesa !== nothing
        for i in 1:min(length(tokens), length(typesa))
            t = as_u64(typesa[i])
            special[i] = (t == 3 || t == 4)
        end
    end
    special_ids = Dict{String,Int}()
    for (i, t) in enumerate(tokens)
        special[i] && (special_ids[t] = i - 1)
    end
    special_sorted = Tuple{String,Int}[(String(k), Int(v)) for (k, v) in sort!(collect(special_ids); by = x -> -length(x[1]))]
    eos = Int[]
    eosv = get(g.meta, "tokenizer.ggml.eos_token_id", nothing)
    if eosv !== nothing
        id = as_u64(eosv)
        id !== nothing && push!(eos, Int(id))
    end
    eog = get(g.meta, "tokenizer.ggml.eog_token_ids", nothing)
    if eog !== nothing
        ea = as_arr(eog)
        ea !== nothing && for v in ea
            id = as_u64(v)
            id !== nothing && !(Int(id) in eos) && push!(eos, Int(id))
        end
    end
    for t in ("<|im_end|>", "<|endoftext|>")
        if haskey(vocab, t) && !(vocab[t] in eos)
            push!(eos, vocab[t])
        end
    end
    bos = nothing
    add_bos = get(g.meta, "tokenizer.ggml.add_bos_token", nothing)
    if add_bos !== nothing && as_u64(add_bos) == 1
        bid = get(g.meta, "tokenizer.ggml.bos_token_id", nothing)
        bid !== nothing && (bos = Int(as_u64(bid)::UInt64))
    end
    ignore = pre in ("qwen4", "tekken", "tekken-num3")
    return Tokenizer(tokens, vocab, merges, pre, ignore, special, special_ids, special_sorted, eos, bos, regex)
end

token_id(t::Tokenizer, s::String) = get(t.vocab, s, nothing)
vocab_size(t::Tokenizer) = length(t.tokens)
is_special(t::Tokenizer, id::Integer) = 0 <= id < length(t.special) && t.special[id + 1]
eos_ids(t::Tokenizer) = copy(t.eos)
bos_id(t::Tokenizer) = t.bos

function token_bytes(t::Tokenizer, id::Integer)
    (0 <= id < length(t.tokens)) || return UInt8[]
    tok = t.tokens[id + 1]
    return t.special[id + 1] ? Vector{UInt8}(codeunits(tok)) : gpt2_token_bytes(tok)
end

function token_grammar_bytes(t::Tokenizer)
    [is_special(t, i) ? UInt8[] : token_bytes(t, i) for i in 0:(vocab_size(t) - 1)]
end

function bpe_piece!(t::Tokenizer, piece::AbstractString, out::Vector{Int})
    enc = gpt2_encode_string(piece)
    if t.ignore_merges && haskey(t.vocab, enc)
        push!(out, t.vocab[enc])
        return
    end
    syms = String[string(c) for c in enc]
    while length(syms) > 1
        best = nothing
        bestrank = typemax(Int)
        besti = 0
        for i in 1:(length(syms) - 1)
            r = get(t.merges, (syms[i], syms[i + 1]), typemax(Int))
            if r < bestrank
                bestrank = r
                best = (syms[i], syms[i + 1])
                besti = i
            end
        end
        best === nothing && break
        a, b = best
        merged = a * b
        new = String[]
        i = 1
        while i <= length(syms)
            if i < length(syms) && syms[i] == a && syms[i + 1] == b
                push!(new, merged)
                i += 2
            else
                push!(new, syms[i])
                i += 1
            end
        end
        syms = new
        # Guard against pathological merges that don't shrink? They always shrink by >=1.
    end
    for s in syms
        id = get(t.vocab, s, nothing)
        if id === nothing
            # Byte-level fallback: emit individual byte tokens if present.
            for b in codeunits(s)
                sym = string(GPT2_B2C[Int(b) + 1])
                idb = get(t.vocab, sym, nothing)
                idb !== nothing && push!(out, idb)
            end
        else
            push!(out, id)
        end
    end
    return
end

function pretokenize!(t::Tokenizer, text::String, out::Vector{Int})
    pos = firstindex(text)
    last = lastindex(text)
    for m in eachmatch(t.regex, text)
        r = m.offset
        # In case the regex leaves a gap (shouldn't for these patterns), emit it too.
        if r > pos
            seg = text[pos:prevind(text, r)]
            if !isempty(seg)
                bpe_piece!(t, seg, out)
            end
        end
        while r <= m.offset + ncodeunits(m.match) - 1
            # advance pos by byte position of match end
            break
        end
        # Compute next byte index after the match.
        endb = m.offset + ncodeunits(m.match)
        pos = endb <= ncodeunits(text) + 1 ? nextind(text, prevind(text, min(endb, ncodeunits(text) + 1))) : endb
        pos = min(pos, last + 1)
        bpe_piece!(t, m.match, out)
    end
    if pos <= last
        seg = text[pos:last]
        isempty(seg) || bpe_piece!(t, seg, out)
    end
    return
end

function _encode_plain(t::Tokenizer, text::String, out::Vector{Int})
    isempty(text) && return
    # Use byte offsets from regex matches directly; SubString by byte ranges is safe on match boundaries.
    lastbyte = ncodeunits(text)
    covered = 0
    for m in eachmatch(t.regex, text)
        startb = m.offset - 1 # 0-based byte start
        if startb > covered
            b = covered + 1
            seg = String(codeunits(text)[b:startb])
            !isempty(seg) && bpe_piece!(t, seg, out)
        end
        bpe_piece!(t, m.match, out)
        covered = startb + ncodeunits(m.match)
    end
    if covered < lastbyte
        seg = String(codeunits(text)[(covered + 1):lastbyte])
        !isempty(seg) && bpe_piece!(t, seg, out)
    end
end

function encode(t::Tokenizer, text::String)
    out = Int[]
    isempty(text) && return out
    if isempty(t.special_sorted)
        _encode_plain(t, text, out)
        return out
    end
    # Find all special tokens in one pass over the text.
    pat = join([replace(sp, r"([\\^$.|?*+()\[\]{}])" => s"\\\1") for (sp, _) in t.special_sorted], "|")
    re = Regex(pat)
    n = ncodeunits(text)
    covered = 0
    for m in eachmatch(re, text)
        startb = m.offset - 1
        if startb > covered
            seg = String(codeunits(text)[(covered + 1):startb])
            !isempty(seg) && _encode_plain(t, seg, out)
        end
        id = get(t.special_ids, m.match, nothing)
        if id !== nothing
            push!(out, id)
        else
            _encode_plain(t, m.match, out)
        end
        covered = startb + ncodeunits(m.match)
    end
    if covered < n
        seg = String(codeunits(text)[(covered + 1):n])
        !isempty(seg) && _encode_plain(t, seg, out)
    end
    return out
end

function encode_special(t::Tokenizer, text::String, add_special::Bool=true)
    ids = encode(t, text)
    if add_special && t.bos !== nothing
        pushfirst!(ids, t.bos)
    end
    return ids
end

function decode(t::Tokenizer, ids::AbstractVector{<:Integer})
    buf = UInt8[]
    for id in ids
        append!(buf, token_bytes(t, id))
    end
    return utf8_lossy(buf)
end

function decode_token(t::Tokenizer, id::Integer)
    decode(t, [id])
end

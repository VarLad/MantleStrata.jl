# Scalar f32 reference math and sampling.

@inline sigmoid(x::Float32) = 1.0f0 / (1.0f0 + exp(-x))
@inline sigmoid(x::Real) = Float32(sigmoid(Float32(x)))
@inline silu(x::Float32) = x * sigmoid(x)
@inline silu(x::Real) = silu(Float32(x))
@inline softplus(x::Float32) = x > 20.0f0 ? x : log1p(exp(x))
@inline softplus(x::Real) = softplus(Float32(x))

function rms_norm!(out::AbstractVector{Float32}, x::AbstractVector{Float32}, w::AbstractVector{Float32},
                   eps::Float32)
    n = length(x)
    @inbounds begin
        s = 0.0f0
        @simd for i in 1:n
            s += x[i] * x[i]
        end
        scale = 1.0f0 / sqrt(s / n + eps)
        @simd for i in 1:n
            out[i] = x[i] * scale * w[i]
        end
    end
    return out
end

function rms_norm(x::AbstractVector{Float32}, w::AbstractVector{Float32}, eps::Float32)
    out = Vector{Float32}(undef, length(x))
    rms_norm!(out, x, w, eps)
end

rms_norm(x, w, eps) = rms_norm(Float32.(x), Float32.(w), Float32(eps))

function l2_norm!(x::AbstractVector{Float32}, eps::Float32)
    s = 0.0f0
    @inbounds @simd for i in eachindex(x)
        s += x[i] * x[i]
    end
    inv = 1.0f0 / max(sqrt(s), eps)
    @inbounds @simd for i in eachindex(x)
        x[i] *= inv
    end
    return x
end

function softmax!(x::AbstractVector{Float32})
    isempty(x) && return x
    m = -Inf32
    @inbounds for v in x
        m = max(m, v)
    end
    s = 0.0f0
    @inbounds for i in eachindex(x)
        v = exp(x[i] - m)
        x[i] = v
        s += v
    end
    inv = s == 0.0f0 ? 0.0f0 : 1.0f0 / s
    @inbounds for i in eachindex(x)
        x[i] *= inv
    end
    return x
end

function softmax_sink!(x::AbstractVector{Float32}, sink::Union{Nothing,Float32})
    sink === nothing && return softmax!(x)
    m = sink
    @inbounds for v in x
        m = max(m, v)
    end
    s = exp(sink - m)
    @inbounds for i in eachindex(x)
        v = exp(x[i] - m)
        x[i] = v
        s += v
    end
    inv = s == 0.0f0 ? 0.0f0 : 1.0f0 / s
    @inbounds for i in eachindex(x)
        x[i] *= inv
    end
    return x
end

function rope_neox!(x::AbstractVector{Float32}, n_rot::Int, pos::Integer, base::Float32)
    half = n_rot ÷ 2
    pos >= 0 || return x
    for i in 0:(half - 1)
        theta = Float64(pos) * (Float64(base) ^ (-2.0 * i / n_rot))
        s = Float32(sin(theta)); c = Float32(cos(theta))
        a = x[i + 1]; b = x[i + half + 1]
        x[i + 1] = a * c - b * s
        x[i + half + 1] = a * s + b * c
    end
    return x
end

function rope_cs(n_rot::Int, base::Float32, pos::Integer)
    half = n_rot ÷ 2
    cs = Vector{NTuple{2,Float32}}(undef, half)
    for i in 0:(half - 1)
        theta = Float64(pos) * (Float64(base) ^ (-2.0 * i / n_rot))
        cs[i + 1] = (Float32(sin(theta)), Float32(cos(theta)))
    end
    return cs
end

function apply_rope_cs!(x::AbstractVector{Float32}, cs)
    half = length(cs)
    for i in 1:half
        s, c = cs[i]
        a = x[i]; b = x[i + half]
        x[i] = a * c - b * s
        x[i + half] = a * s + b * c
    end
    return x
end

function imrope_axis(i::Int, sections::NTuple{4,Int})
    period = sum(sections)
    j = period == 0 ? i : i % period
    axis = j % 3
    j ÷ 3 < sections[axis + 1] ? axis : 3
end

function rope_mrope!(x::AbstractVector{Float32}, n_rot::Int, pos, sections::NTuple{4,Int}, base::Float32)
    half = n_rot ÷ 2
    theta_scale = Float64(base) ^ (-2.0 / n_rot)
    for i in 0:(half - 1)
        sec = imrope_axis(i, sections)
        theta = Float64(pos[sec + 1]) * (theta_scale ^ i)
        s = Float32(sin(theta)); c = Float32(cos(theta))
        a = x[i + 1]; b = x[i + half + 1]
        x[i + 1] = a * c - b * s
        x[i + half + 1] = a * s + b * c
    end
    return x
end

function argmax(x::AbstractVector)
    isempty(x) && return 0
    b = 1
    @inbounds for i in 2:length(x)
        if x[i] > x[b]
            b = i
        end
    end
    return b - 1 # 0-based, matching Rust ops::argmax
end

# Stable descending top-k with ties to lower index (0-based indices).
function top_k(p::AbstractVector, k::Integer)
    k <= 0 && return Int[]
    n = length(p)
    idx = collect(0:(n - 1))
    sort!(idx; by = i -> (-Float64(p[i + 1]), i))
    return idx[1:min(k, n)]
end

function release_softmax!(x::AbstractVector{Float32})
    return softmax!(x)
end

# Scratch belongs to one sampler, never to the model shared by requests.
struct SamplingWorkspace
    candidates::Vector{Tuple{Int,Float32}}
    counts::Dict{Int,Int}
end
SamplingWorkspace() = SamplingWorkspace(Tuple{Int,Float32}[], Dict{Int,Int}())

mutable struct Sampler
    temp::Float32
    top_k::Int
    top_p::Float32
    min_p::Float32
    presence::Float32
    frequency::Float32
    repeat::Float32
    last_n::Int
    rng::UInt64
    dry_mult::Float32
    dry_base::Float32
    dry_allowed::Int
    dry_breakers::Vector{Bool}
    tool_tags::Union{Nothing,Tuple{Int,Int}}
    hist::Vector{Int}
    in_tool::Bool
    think_temp::Union{Nothing,Float32}
    answer_temp::Union{Nothing,Float32}
    workspace::SamplingWorkspace
end

function Sampler(; temp=0.0f0, top_k=0, top_p=1.0f0, min_p=0.0f0, presence=0.0f0, frequency=0.0f0,
                 repeat=1.0f0, last_n=64, rng=UInt64(1), dry_mult=0.0f0, dry_base=1.75f0,
                 dry_allowed=2, dry_breakers=Bool[], tool_tags=nothing,
                 think_temp=nothing, answer_temp=nothing)
    Sampler(Float32(temp), Int(top_k), Float32(top_p), Float32(min_p), Float32(presence),
            Float32(frequency), Float32(repeat), Int(last_n), UInt64(rng), Float32(dry_mult),
            Float32(dry_base), Int(dry_allowed), dry_breakers, tool_tags, Int[], false,
            think_temp === nothing ? nothing : Float32(think_temp),
            answer_temp === nothing ? nothing : Float32(answer_temp), SamplingWorkspace())
end

greedy_sampler() = Sampler()

has_penalties(s::Sampler) = s.dry_mult > 0 || (s.last_n != 0 && (s.repeat != 1 || s.presence != 0 || s.frequency != 0))

# Counts are consumed before DRY starts, so both phases can share one table.
function dry_lengths!(s::Sampler)
    best = empty!(s.workspace.counts)
    h = s.hist
    n = length(h)
    (s.dry_mult <= 0 || n < 2) && return best
    brk = t -> t < length(s.dry_breakers) && s.dry_breakers[t + 1]
    last = h[n]
    brk(last) && return best
    min_len = max(s.dry_allowed, 1)
    for i in 0:(n - 2)
        h[i + 1] != last && continue
        len = 1
        while len < 64 && len <= i && len <= n - 1 && h[i - len + 1] == h[n - len] && !brk(h[i - len + 1])
            len += 1
        end
        if len >= min_len && i + 2 <= n
            e = h[i + 2]
            best[e] = max(get(best, e, 0), len)
        end
    end
    return best
end

function dry_penalties(s::Sampler)
    [(t, s.dry_mult * s.dry_base^(len - max(s.dry_allowed, 1))) for (t, len) in dry_lengths!(s)]
end

function apply_penalties!(s::Sampler, logits::AbstractVector{Float32})
    # Default sampling has no penalties. Avoid copying and counting the history.
    has_penalties(s) || return logits
    if !s.in_tool
        n = s.last_n < 0 ? length(s.hist) : s.last_n
        last = @view s.hist[max(1, length(s.hist) - n + 1):end]
        counts = empty!(s.workspace.counts)
        for t in last
            counts[t] = get(counts, t, 0) + 1
        end
        for (t, cnt) in counts
            t + 1 <= length(logits) || continue
            x = logits[t + 1]
            if s.repeat != 1
                logits[t + 1] = x > 0 ? x / s.repeat : x * s.repeat
            end
            if s.presence != 0 || s.frequency != 0
                logits[t + 1] -= s.presence + s.frequency * cnt
            end
        end
        s.dry_mult > 0 || return logits
        for (t, len) in dry_lengths!(s)
            p = s.dry_mult * s.dry_base^(len - max(s.dry_allowed, 1))
            t + 1 <= length(logits) && (logits[t + 1] -= p)
        end
    end
    return logits
end

rand01!(s::Sampler) = begin
    x = s.rng
    x = x ⊻ (x << 13); x = x ⊻ (x >> 7); x = x ⊻ (x << 17)
    s.rng = x
    Float32(x >> 40) / Float32(1 << 24)
end

function filter_candidates!(s::Sampler, c::Vector{Tuple{Int,Float32}}, ordered::Bool=false)
    # Keep the token ID as a tie-breaker, including at the cutoff.
    rank = x -> (-x[2], x[1])
    if ordered
        # Already sorted and bounded by the streaming selection below.
    elseif s.top_k > 0 && s.top_k < length(c)
        sort!(c; alg=PartialQuickSort(1:s.top_k), by=rank)
        resize!(c, s.top_k)
    else
        sort!(c; by=rank, alg=QuickSort)
    end
    total = sum(x -> x[2], c; init = 0.0f0)
    acc = 0.0f0
    n = length(c)
    for (j, x) in enumerate(c)
        acc += x[2]
        if acc >= s.top_p * total
            n = j
            break
        end
    end
    resize!(c, n)
    if s.min_p > 0
        w = s.min_p^(1.0f0 / s.temp)
        filter!(x -> x[2] >= w, c)
    end
    return c
end

# Tokens arrive in ID order, so equal weights stay in their original order.
# Only insert candidates that beat the current cutoff. Avoid a vocabulary-sized
# array for the small top-k values typically used during generation.
@inline function insert_candidate!(c, k, id, weight)
    if length(c) < k
        push!(c, (id, weight))
    elseif weight <= last(c)[2]
        return
    end
    j = length(c)
    while j > 1 && c[j-1][2] < weight
        c[j] = c[j-1]
        j -= 1
    end
    c[j] = (id, weight)
end

# The mutating variant borrows storage until the next sample.
candidates(s::Sampler, logits::AbstractVector{Float32}) = copy(candidates!(s, logits))

function candidates!(s::Sampler, logits::AbstractVector{Float32})
    m = maximum(logits)
    lo = m - 21.0f0 * s.temp
    c = empty!(s.workspace.candidates)
    bounded = 0 < s.top_k <= 128
    for (i, l) in enumerate(logits)
        if l >= lo
            x = (l - m) / s.temp
            if x > -20.0f0
                bounded ? insert_candidate!(c, s.top_k, i - 1, exp(x)) : push!(c, (i - 1, exp(x)))
            end
        end
    end
    filter_candidates!(s, c, bounded)
    return c
end

function draw(s::Sampler, c::Vector{Tuple{Int,Float32}})
    isempty(c) && error("the forward pass produced NaN or infinite logits")
    total = sum(x -> x[2], c; init = 0.0f0)
    r = rand01!(s) * total
    for (i, p) in c
        r -= p
        if r < 0
            return i
        end
    end
    return c[end][1]
end

function note_token!(s::Sampler, t::Int)
    if s.tool_tags !== nothing
        open, close = s.tool_tags
        if t == open
            s.in_tool = true
            return
        elseif t == close
            s.in_tool = false
            return
        end
    end
    s.in_tool && return
    push!(s.hist, t)
    return
end

"""Reference speculative verify accept: returns `(accepted, token)`. If accepted,
`token == draft`; otherwise `token` is a replacement drawn from the target
distribution with the rejected draft removed."""
function accept_token!(s::Sampler, logits::AbstractVector{Float32}, draft::Int)
    if s.temp <= 0
        apply_penalties!(s, logits)
        l = argmax(logits)
        isfinite(logits[l + 1]) || error("the forward pass produced NaN or infinite logits")
        note_token!(s, l)
        return (l == draft, l)
    else
        apply_penalties!(s, logits)
        c = candidates!(s, logits)
        isempty(c) && error("the forward pass produced NaN or infinite logits")
        q = 0.0f0
        for (tok, w) in c
            if tok == draft
                q = w
                break
            end
        end
        total = sum(x -> x[2], c; init = 0.0f0)
        if rand01!(s) * total < q
            note_token!(s, draft)
            return (true, draft)
        end
        c2 = filter!(x -> x[1] != draft, c)
        x = draw(s, c2)
        note_token!(s, x)
        return (false, x)
    end
end

function pick!(s::Sampler, logits::AbstractVector{Float32})
    if s.temp <= 0
        apply_penalties!(s, logits)
        l = argmax(logits)
        isfinite(logits[l + 1]) || error("the forward pass produced NaN or infinite logits")
        note_token!(s, l)
        return l
    else
        apply_penalties!(s, logits)
        c = candidates!(s, logits)
        l = draw(s, c)
        note_token!(s, l)
        return l
    end
end

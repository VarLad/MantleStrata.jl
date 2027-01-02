# Qwen4 CPU decode. Resolve GGUF names, aliases and merged tensor splits once.
# Only small vectors are unpacked here. Expert matrices remain mapped views;
# the workspace must not duplicate the model or pre-dequantize all experts.
struct HybridLayer
    weights::Dict{Symbol,Tensor}
    norms::Dict{Symbol,Vector{Float32}}
    qnorm::Vector{Float32}
    knorm::Vector{Float32}
end

function hybrid_layer(m, il)
    w = Dict{Symbol,Tensor}()
    norms = Dict{Symbol,Vector{Float32}}()
    function matrix(key, name=string(key)*".weight")
        has_layer_tensor(m.w, il, name) && (w[key] = layer_tensor(m.w, il, name))
    end
    function norm(key, name=string(key)*".weight")
        norms[key] = tensor_to_f32(layer_tensor(m.w, il, name))
    end
    for key in (:hc_attn_down, :hc_attn_up, :hc_attn_inject, :hc_ffn_down,
                :hc_ffn_up, :hc_ffn_inject, :ffn_gate, :ffn_up, :ffn_down,
                :ffn_gate_inp, :ffn_gate_exps, :ffn_up_exps, :ffn_down_exps,
                :ffn_gate_shexp, :ffn_up_shexp, :ffn_down_shexp, :ffn_gate_inp_shexp)
        matrix(key)
    end
    norm(:hc_attn_norm)
    norm(:hc_ffn_norm)
    if has_layer_tensor(m.w, il, "ple_key.weight")
        matrix(:ple_key)
        matrix(:ple_value)
        for key in (:ple_norm_key, :ple_norm_query, :ple_norm_conv, :ple_conv1d)
            norm(key)
        end
    end
    if m.cfg.layers[il+1] == :delta
        for key in (:attn_qkv, :attn_gate, :ssm_beta, :ssm_alpha, :ssm_out)
            matrix(key)
        end
        norm(:ssm_conv1d)
        norm(:ssm_norm)
        norm(:ssm_dt, "ssm_dt.bias")
        norm(:ssm_a, "ssm_a")
        length(norms[:ssm_norm]) == ssm_dv(m.cfg) || error("invalid delta norm")
        return HybridLayer(w, norms, Float32[], Float32[])
    end
    for key in (:attn_q, :attn_k, :attn_v, :attn_output)
        matrix(key)
    end
    if m.cfg.idx_top_k > 0 && has_layer_tensor(m.w, il, "indexer.k_proj.weight")
        matrix(:index_k, "indexer.k_proj.weight")
        matrix(:index_q, "indexer.q_proj.weight")
        norm(:index_k, "indexer.k_norm.weight")
        norm(:index_q, "indexer.q_norm.weight")
        length(norms[:index_k]) == length(norms[:index_q]) == m.cfg.idx_head_dim ||
            error("invalid indexer norms")
    end
    norm(:attn_q_norm)
    norm(:attn_k_norm)
    length(norms[:attn_q_norm]) == length(norms[:attn_k_norm]) == m.cfg.head_dim ||
        error("invalid attention norms")
    HybridLayer(w, norms, norms[:attn_q_norm], norms[:attn_k_norm])
end

"""
    HybridWorkspace(model; context=512)

Scratch for one CPU Qwen4 decoding stream (dense or MoE). Reserve KV and QSA
capacity with `reserve_decode!(ws, state)`. Context is a reservation, not a limit.
`step!(ws, state, token)` borrows the logits until the next step. Copy them to
retain a result. The ordinary model overload returns an independent vector.

Use a separate workspace and State per concurrent stream. Only State owns
the token history, so snapshots never copy these temporary projections.
"""
Base.@kwdef struct HybridWorkspace <: AbstractDecodeWorkspace
    model::Model
    context::Int
    layers::Vector{HybridLayer}
    embedding::Tensor
    head::Tensor
    output_norm::Vector{Float32}
    output_down::Tensor
    output_up::Tensor
    rows::Vector{Float32}
    logits::Vector{Float32}
    # Hyper-connection residual streams. Injection weights must stay alive
    # until the attention or feed-forward result has been written back.
    residual::Vector{Float32}
    normalized::Vector{Float32}
    low::Vector{Float32}
    high::Vector{Float32}
    inject::Vector{Float32}
    hidden::Vector{Float32}
    result::Vector{Float32}
    # The gated query contains both Q and the output gate. Normalizing Q
    # in place would destroy the gate needed at the end of attention.
    qg::Vector{Float32}
    q::Vector{Float32}
    k::Vector{Float32}
    v::Vector{Float32}
    mixed::Vector{Float32}
    scores::Vector{Float32}
    cs::Vector{NTuple{2,Float32}}
    block_cs::Vector{NTuple{2,Float32}}
    block_pos::Vector{Int}
    index_k::Vector{Float32}
    index_q::Vector{Float32}
    block_scores::Vector{Float32}
    blocks::Vector{Int}
    cells::Vector{Int}
    # DeltaNet recurrence and convolution history live in State, not here.
    qkv::Vector{Float32}
    z::Vector{Float32}
    beta::Vector{Float32}
    alpha::Vector{Float32}
    conv_out::Vector{Float32}
    delta_out::Vector{Float32}
    delta_head::Vector{Float32}
    # Reuse a single pair of gate/up buffers across experts.
    gate::Vector{Float32}
    up::Vector{Float32}
    expert_out::Vector{Float32}
    router::Vector{Float32}
    selected::Vector{Int}
    shared_gate::Vector{Float32}
    ple_rows::Vector{UInt64}
    ple_emb::Vector{Float32}
    ple_key_raw::Vector{Float32}
    ple_value::Vector{Float32}
    ple_key::Vector{Float32}
    ple_query::Vector{Float32}
    ple_gated::Vector{Float32}
    ple_norm::Vector{Float32}
end

function supports_hybrid(m::Model)
    c = m.cfg
    c.arch == "qwen4exp" && c.hc_n > 0 && !c.attn_sinks && !any(c.swa) &&
        (m.ple === nothing || m.ple.rows_mode != :disk)
end

function HybridWorkspace(m::Model; context::Int=512)
    supports_hybrid(m) || throw(ArgumentError("expected Qwen4 with in-memory PLE"))
    context > 0 || throw(ArgumentError("context must be positive"))
    c = m.cfg
    n = c.n_embd
    d = n*c.hc_n
    nq = c.head_dim*c.n_head
    nk = c.head_dim*c.n_head_kv
    channels = c.ssm_d_inner + 2*c.ssm_n_group*c.ssm_d_state
    layers = [hybrid_layer(m, il) for il in 0:c.n_layer-1]
    weight(name) = get_tensor(m.w, name * ".weight")
    emb = weight("token_embd")
    head = has_tensor(m.w, "output.weight") ? weight("output") : emb
    od, ou = weight("output_hc_down"), weight("output_hc_up")
    # Use actual tensor widths: some MoE GGUFs omit feed_forward_length
    # and shared experts may have a different intermediate dimension.
    width = max(head.cols, od.cols, ou.cols)
    for l in layers, t in values(l.weights)
        width = max(width, t.cols)
    end
    emb.cols == n && emb.rows >= c.n_vocab || error("invalid token embedding")
    buf(k) = Vector{Float32}(undef, k)
    reserve(T, k) = sizehint!(T[], k)
    f = max(c.n_ff, c.n_ff_exp, c.n_ff_shexp)
    ple = m.ple
    pd = ple === nothing ? 0 : d
    cs() = Vector{NTuple{2,Float32}}(undef, c.n_rot ÷ 2)
    HybridWorkspace(; model=m, context, layers, embedding=emb, head,
        output_norm=tensor_to_f32(weight("output_hc_norm")), output_down=od, output_up=ou,
        rows=buf(width*Threads.nthreads()), logits=buf(c.n_vocab),
        residual=buf(d), normalized=buf(d), low=buf(c.hc_rank), high=buf(d),
        inject=buf(c.hc_n), hidden=buf(n), result=buf(n),
        qg=buf(c.q_gate ? 2nq : nq), q=buf(nq), k=buf(nk), v=buf(nk),
        mixed=buf(nq), scores=reserve(Float32, score_capacity(c, context)), cs=cs(), block_cs=cs(),
        block_pos=zeros(Int,4), index_k=buf(c.idx_head_dim),
        index_q=buf(c.idx_head_dim*c.idx_n_head),
        block_scores=reserve(Float32,cld(context,QSA_POOL)),
        blocks=reserve(Int,cld(context,QSA_POOL)), cells=reserve(Int,context),
        qkv=buf(channels), z=buf(c.ssm_d_inner), beta=buf(c.ssm_dt_rank),
        alpha=buf(c.ssm_dt_rank), conv_out=buf(channels), delta_out=buf(c.ssm_d_inner),
        delta_head=buf(ssm_dv(c)), gate=buf(f), up=buf(f), expert_out=buf(n),
        router=buf(c.n_expert), selected=reserve(Int,c.n_expert), shared_gate=buf(1),
        ple_rows=reserve(UInt64, ple === nothing ? 0 : 2*ple.heads_per_ngram),
        ple_emb=buf(n), ple_key_raw=buf(pd), ple_value=buf(n), ple_key=buf(pd),
        ple_query=buf(pd), ple_gated=buf(pd), ple_norm=buf(pd))
end

# Evaluate the same Float64 expressions as rope_cs/rope_mrope!, once per
# position. In particular, do not replace the power by an iterative product.
function hybrid_rope!(cs, c, pos, positions)
    sections = c.mrope_sections
    scale = Float64(c.rope_base)^(-2.0/c.n_rot)
    for i in 0:length(cs)-1
        theta = if sections === nothing
            Float64(pos) * Float64(c.rope_base)^(-2.0*i/c.n_rot)
        else
            Float64(positions[imrope_axis(i, sections)+1]) * (scale^i)
        end
        cs[i+1] = (Float32(sin(theta)), Float32(cos(theta)))
    end
    return cs
end

# Match top_k exactly, including the zero-based token ID tie-breaker.
# In-place partial sorting lets the router and sparse attention share the
# algorithm without sharing mutable storage or sorting the discarded tail.
function select_indices!(ids, scores, k)
    n = length(scores)
    k = clamp(k, 0, n)
    k == 0 && return empty!(ids)
    resize!(ids, n)
    for j in eachindex(ids)
        ids[j] = j-1
    end
    sort!(ids; by=i -> (-Float64(scores[i+1]), i), alg=PartialQuickSort(1:k))
    return resize!(ids, k)
end

function hybrid_read!(ws, norm, down, up)
    c = ws.model.cfg
    n = c.n_embd
    streams = Float32(c.hc_n)
    gnorm!(ws.model, ws.residual, norm, ws.normalized)
    decode_mv!(ws.low, ws, down, ws.normalized)
    for i in eachindex(ws.low)
        ws.low[i] = silu(ws.low[i] / streams)
    end
    decode_mv!(ws.high, ws, up, ws.low)
    fill!(ws.hidden, 0f0)
    for s in 0:c.hc_n-1, i in 1:n
        j = s*n + i
        ws.hidden[i] += ws.normalized[j] * sigmoid(ws.high[j]) / streams
    end
    return ws.hidden
end

function hybrid_delta!(ws, il, l, state)
    w = l.weights
    decode_mv!(ws.qkv, ws, w[:attn_qkv], ws.hidden)
    decode_mv!(ws.z, ws, w[:attn_gate], ws.hidden)
    decode_mv!(ws.beta, ws, w[:ssm_beta], ws.hidden)
    decode_mv!(ws.alpha, ws, w[:ssm_alpha], ws.hidden)
    deltanet_mix!(ws.model, il, ws.qkv, ws.z, ws.beta, ws.alpha, state.conv, state.s, ws)
    return decode_mv!(ws.result, ws, w[:ssm_out], ws.delta_out)
end

function hybrid_attention!(ws, il, l, state, st)
    m, w, pos = ws.model, l.weights, st.pos
    c = m.cfg
    cells = 0:pos
    if haskey(w, :index_k)
        decode_mv!(ws.index_k, ws, w[:index_k], ws.hidden)
        qsa_append!(m, il, state.ik, ws.index_k, pos, ws)
        # A partial pool is always visible. Only completed blocks compete.
        if (pos+1) ÷ QSA_POOL > c.idx_top_k ÷ QSA_POOL
            decode_mv!(ws.index_q, ws, w[:index_q], ws.hidden)
            cells = qsa_select(m, il, ws.index_q, state.ik, pos, st.rope_pos, ws)
        end
    end
    decode_mv!(ws.qg, ws, w[:attn_q], ws.hidden)
    decode_mv!(ws.k, ws, w[:attn_k], ws.hidden)
    decode_mv!(ws.v, ws, w[:attn_v], ws.hidden)
    attn_mix!(m, il, ws.qg, ws.k, ws.v, state.k, state.v, state.window,
              cells, pos, st.rope_pos, ws)
    return decode_mv!(ws.result, ws, w[:attn_output], ws.mixed)
end

function hybrid_ffn!(ws, gate, up, down)
    # resize! preserves capacity. The shared FFN can be wider than a routed
    # expert, but the result is consumed before the next projection begins.
    resize!(ws.gate, gate.rows)
    resize!(ws.up, up.rows)
    decode_mv!(ws.gate, ws, gate, ws.hidden)
    decode_mv!(ws.up, ws, up, ws.hidden)
    ws.gate .= silu.(ws.gate) .* ws.up
    return decode_mv!(ws.expert_out, ws, down, ws.gate)
end

function hybrid_moe!(ws, w)
    c = ws.model.cfg
    p = decode_mv!(ws.router, ws, w[:ffn_gate_inp], ws.hidden)
    c.router_sigmoid ? (p .= sigmoid.(p)) : softmax!(p)
    ids = select_indices!(ws.selected, p, c.n_expert_used)
    sump = max(sum((p[e+1] for e in ids); init=0f0), 6.103515625f-5)
    scale = 1f0 / sump * (c.expert_weights_scale == 0 ? 1f0 : c.expert_weights_scale)
    # Parallelize within a projection, never across this reduction. Reordering
    # additions here can change the next layer's routing decision.
    y = fill!(ws.result, 0f0)
    for e in ids
        gate = tensor_expert(w[:ffn_gate_exps], e, c.n_expert)
        up = tensor_expert(w[:ffn_up_exps], e, c.n_expert)
        down = tensor_expert(w[:ffn_down_exps], e, c.n_expert)
        o = hybrid_ffn!(ws, gate, up, down)
        wt = p[e+1] * scale
        for i in eachindex(y)
            y[i] += wt * o[i]
        end
    end
    if haskey(w, :ffn_up_shexp)
        wt = haskey(w, :ffn_gate_inp_shexp) ?
            sigmoid(decode_mv!(ws.shared_gate, ws, w[:ffn_gate_inp_shexp], ws.hidden)[1]) : 1f0
        o = hybrid_ffn!(ws, w[:ffn_gate_shexp], w[:ffn_up_shexp], w[:ffn_down_shexp])
        for i in eachindex(y)
            y[i] += wt * o[i]
        end
    end
    return y
end

function step!(ws::HybridWorkspace, st::State, token::Integer)
    m = ws.model
    c = m.cfg
    length(st.layers) == c.n_layer || throw(DimensionMismatch("state layer count"))
    tensor_dequant_row!(ws.embedding, clamp(Int(token), 0, c.n_vocab-1), ws.hidden)
    for s in 0:c.hc_n-1
        copyto!(ws.residual, s*c.n_embd+1, ws.hidden, 1, c.n_embd)
    end
    if m.ple !== nothing
        ple_append_rows!(m, st.ple_prev, Int(token), empty!(ws.ple_rows))
        # supports_hybrid guarantees a resident table. Decode into the
        # reserved slices directly, keeping disk cache locks and tasks
        # out of this specialization.
        d = c.n_embd_ple
        length(ws.ple_emb) == d * length(ws.ple_rows) || throw(DimensionMismatch())
        for (i, row) in enumerate(ws.ple_rows)
            dst = view(ws.ple_emb, (i-1)*d+1:i*d)
            tensor_dequant_row!(m.ple.table, Int(row), dst)
        end
    end
    hybrid_rope!(ws.cs, c, st.pos, st.rope_pos)
    for i in eachindex(ws.layers)
        il = i-1
        l = ws.layers[i]
        w = l.weights
        if haskey(w, :ple_key)
            decode_mv!(ws.ple_key_raw, ws, w[:ple_key], ws.ple_emb)
            decode_mv!(ws.ple_value, ws, w[:ple_value], ws.ple_emb)
            ple_mix!(m, il, ws.residual, ws.ple_key_raw, ws.ple_value, st.ple_hist, ws)
        end
        inject = haskey(w, :hc_attn_inject)
        hybrid_read!(ws, l.norms[:hc_attn_norm], w[:hc_attn_down], w[:hc_attn_up])
        inject && decode_mv!(ws.inject, ws, w[:hc_attn_inject], ws.normalized)
        ls = st.layers[i]
        if ls isa RecurrentState
            hybrid_delta!(ws, il, l, ls)
        else
            att = ls::AttnState
            att.k.hd == att.v.hd == c.head_dim && att.k.nkv == att.v.nkv == c.n_head_kv ||
                throw(DimensionMismatch("state KV layout"))
            hybrid_attention!(ws, il, l, att, st)
        end
        inject && hc_write!(ws.residual, ws.result, ws.inject)
        inject = haskey(w, :hc_ffn_inject)
        hybrid_read!(ws, l.norms[:hc_ffn_norm], w[:hc_ffn_down], w[:hc_ffn_up])
        inject && decode_mv!(ws.inject, ws, w[:hc_ffn_inject], ws.normalized)
        ffn = is_moe_layer(c, il) ? hybrid_moe!(ws, w) :
            hybrid_ffn!(ws, w[:ffn_gate], w[:ffn_up], w[:ffn_down])
        inject && hc_write!(ws.residual, ffn, ws.inject)
    end
    st.pos += 1
    fill!(st.rope_pos, st.rope_pos[1]+1)
    hybrid_read!(ws, ws.output_norm, ws.output_down, ws.output_up)
    return decode_mv!(ws.logits, ws, ws.head, ws.hidden)
end

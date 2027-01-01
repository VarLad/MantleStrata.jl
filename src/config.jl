# Model hyperparameters read from GGUF metadata, focused on qwen4exp.

struct ArchInfo
    hybrid::Bool
    q_gate::Bool
    k_interleave::Bool
    aliases::Vector{Tuple{String,String}}
end

function arch_info(name::String)
    if name == "qwen35" || name == "qwen35moe"
        return ArchInfo(true, true, false, Tuple{String,String}[])
    elseif name == "qwen4exp"
        return ArchInfo(true, true, false, Tuple{String,String}[])
    elseif name == "qwen3next"
        return ArchInfo(true, true, true, Tuple{String,String}[])
    elseif name == "sensenova_loop"
        return ArchInfo(true, true, false, [("mhc_attn.weight", "hc_attn_fn.weight"),
                                           ("mhc_attn.bias", "hc_attn_fn.bias"),
                                           ("mhc_ffn.weight", "hc_ffn_fn.weight"),
                                           ("mhc_ffn.bias", "hc_ffn_fn.bias")])
    elseif name == "flint"
        return ArchInfo(false, false, false, [("post_attention_norm.weight", "ffn_norm.weight")])
    elseif name in ("qwen3", "qwen3moe", "mellum", "minicpm5_moe")
        return ArchInfo(false, false, false, [("post_attention_norm.weight", "ffn_norm.weight")])
    end
    return nothing
end

const SUPPORTED_ARCHS = ("qwen3", "qwen3moe", "qwen3next", "qwen35", "qwen35moe", "qwen4exp", "flint", "mellum", "sensenova_loop", "minicpm5_moe")

struct ModelConfig
    arch::String
    n_layer::Int
    n_nextn::Int
    n_embd::Int
    n_head::Int
    n_head_kv::Int
    head_dim::Int
    n_rot::Int
    mrope_sections::Union{Nothing,NTuple{4,Int}}
    rope_base::Float32
    eps::Float32
    n_vocab::Int
    n_ff::Int
    n_expert::Int
    n_expert_used::Int
    n_ff_exp::Int
    n_ff_shexp::Int
    n_dense::Int
    expert_weights_scale::Float32
    router_sigmoid::Bool
    n_swa::Int
    swa::Vector{Bool}
    rope_layer::Vector{Bool}
    attn_sinks::Bool
    ssm_d_inner::Int
    ssm_d_state::Int
    ssm_n_group::Int
    ssm_dt_rank::Int
    ssm_conv::Int
    hc_n::Int
    hc_rank::Int
    n_embd_ple::Int
    idx_n_head::Int
    idx_head_dim::Int
    idx_top_k::Int
    layers::Vector{Symbol}  # :delta or :attn
    q_gate::Bool
    k_interleave::Bool
    aliases::Vector{Tuple{String,String}}
    phys_layer::Vector{Int}
end

is_moe(c::ModelConfig) = c.n_expert > 0
is_moe_layer(c::ModelConfig, il::Integer) = c.n_expert > 0 && il >= c.n_dense
ssm_dv(c::ModelConfig) = c.ssm_d_inner ÷ max(c.ssm_dt_rank, 1)

function opt_u64(g::GGUF, arch::String, k::String, default::Integer=0)
    v = get(g.meta, "$arch.$k", nothing)
    v === nothing && return Int(default)
    u = as_u64(v)
    u === nothing && error("$arch.$k: not an integer")
    Int(u)
end

function req_u64(g::GGUF, arch::String, k::String)
    key = "$arch.$k"
    haskey(g.meta, key) || error("missing GGUF key $key")
    u = as_u64(g.meta[key])
    u === nothing && error("$key: not an integer")
    Int(u)
end

function opt_f32(g::GGUF, arch::String, k::String, default::Float32)
    v = get(g.meta, "$arch.$k", nothing)
    v === nothing && return default
    f = as_f32(v)
    f === nothing && error("$arch.$k: not a number")
    Float32(f)
end

function config_from_gguf(g::GGUF)
    archv = get(g.meta, "general.architecture", nothing)
    archv === nothing && error("missing GGUF key general.architecture")
    arch = as_str(archv)
    arch === nothing && error("general.architecture: not a string")
    info = arch_info(arch)
    info === nothing && error("unsupported architecture '$arch' (supported: $(join(SUPPORTED_ARCHS, ", ")))")
    n_nextn = opt_u64(g, arch, "nextn_predict_layers")
    block_count = req_u64(g, arch, "block_count")
    n_layer = block_count - n_nextn
    n_nextn <= block_count || error("nextn_predict_layers $n_nextn > block_count $block_count")

    rec = get(g.meta, "$arch.attention.recurrent_layers", nothing)
    layers = if rec !== nothing
        arr = as_arr(rec); arr === nothing && error("$arch.attention.recurrent_layers: not an array")
        length(arr) >= n_layer || error("$arch.attention.recurrent_layers has $(length(arr)) entries for $n_layer layers")
        [as_u64(arr[i]) != 0 ? :delta : :attn for i in 1:n_layer]
    elseif info.hybrid
        every = opt_u64(g, arch, "full_attention_interval", 4)
        every == 0 && (every = 4)
        [((i) % every == 0) ? :attn : :delta for i in 1:n_layer]
    else
        fill(:attn, n_layer)
    end
    has_delta = any(==(:delta), layers)
    ssm(k) = has_delta ? req_u64(g, arch, k) : opt_u64(g, arch, k)

    n_embd = req_u64(g, arch, "embedding_length")
    n_head = req_u64(g, arch, "attention.head_count")
    n_head_kv = req_u64(g, arch, "attention.head_count_kv")
    hd = opt_u64(g, arch, "attention.key_length")
    head_dim = hd == 0 ? n_embd ÷ n_head : hd
    n_expert = opt_u64(g, arch, "expert_count")
    n_expert <= 512 || error("$n_expert experts (at most 512 supported)")
    n_dense = opt_u64(g, arch, "leading_dense_block_count")
    n_dense <= n_layer || error("$n_dense leading dense blocks for $n_layer layers")

    swa = fill(false, n_layer)
    swp = get(g.meta, "$arch.attention.sliding_window_pattern", nothing)
    if swp !== nothing
        arr = as_arr(swp); arr === nothing && error("$arch.attention.sliding_window_pattern: not an array")
        length(arr) >= n_layer || error("$arch.attention.sliding_window_pattern has $(length(arr)) entries for $n_layer layers")
        swa = [as_bool(arr[i]) === true for i in 1:n_layer]
    end
    n_swa = opt_u64(g, arch, "attention.sliding_window")
    any(swa) && n_swa == 0 && error("sliding-window layers without attention.sliding_window")

    rope_layer = fill(true, n_layer)
    rp = get(g.meta, "$arch.attention.rope_pattern", nothing)
    if rp !== nothing
        arr = as_arr(rp); arr !== nothing || error("$arch.attention.rope_pattern: not an array")
        length(arr) >= n_layer || error("$arch.attention.rope_pattern too short")
        rope_layer = [as_bool(arr[i]) === true for i in 1:n_layer]
    end

    emb = get(g.tensors, "token_embd.weight", nothing)
    emb === nothing && error("missing tensor token_embd.weight")
    n_vocab = length(emb.dims) >= 2 ? Int(emb.dims[2]) : 1

    mrope = nothing
    ms = get(g.meta, "$arch.rope.dimension_sections", nothing)
    if ms !== nothing
        arr = as_arr(ms)
        if arr !== nothing && length(arr) >= 4
            vals = [as_u64(arr[i]) for i in 1:4]
            if all(x -> x !== nothing, vals)
                mrope = (Int(vals[1]), Int(vals[2]), Int(vals[3]), Int(vals[4]))
            end
        end
    end

    # Physical layer mapping for looped/absent layers (mirrors config.rs).
    has_blk(il) = haskey(g.tensors, "blk.$il.attn_norm.weight") || haskey(g.tensors, "blk.$il.hc_attn_norm.weight")
    fm = nothing
    for il in 0:(n_layer - 1)
        if !has_blk(il)
            fm = il
            break
        end
    end
    phys_layer = Int[]
    for il in 0:(n_layer - 1)
        if has_blk(il)
            push!(phys_layer, il)
        elseif fm !== nothing && fm > 0
            me = n_layer
            for j in fm:(n_layer - 1)
                if has_blk(j)
                    me = j
                    break
                end
            end
            span = max(min(me - fm, fm), 1)
            push!(phys_layer, (fm - span) + mod(il - fm, span))
        else
            push!(phys_layer, il)
        end
    end

    eps = opt_f32(g, arch, "attention.layer_norm_rms_epsilon", 0.0f0)
    haskey(g.meta, "$arch.attention.layer_norm_rms_epsilon") || error("missing rms epsilon")
    config = ModelConfig(
        arch, n_layer, n_nextn, n_embd, n_head, n_head_kv, head_dim,
        opt_u64(g, arch, "rope.dimension_count", head_dim) == 0 ? head_dim : opt_u64(g, arch, "rope.dimension_count", head_dim),
        mrope, opt_f32(g, arch, "rope.freq_base", 10000.0f0), eps, n_vocab,
        opt_u64(g, arch, "feed_forward_length"),
        n_expert, opt_u64(g, arch, "expert_used_count"),
        opt_u64(g, arch, "expert_feed_forward_length"),
        opt_u64(g, arch, "expert_shared_feed_forward_length"),
        n_dense, opt_f32(g, arch, "expert_weights_scale", 0.0f0),
        arch in ("flint", "minicpm5_moe") && opt_u64(g, arch, "expert_gating_func") == 2,
        n_swa, swa, rope_layer, haskey(g.tensors, "blk.0.attn_sinks.weight"),
        ssm("ssm.inner_size"), ssm("ssm.state_size"), ssm("ssm.group_count"),
        ssm("ssm.time_step_rank"), ssm("ssm.conv_kernel"),
        opt_u64(g, arch, "hyper_connection.count"), opt_u64(g, arch, "hyper_connection.low_rank"),
        opt_u64(g, arch, "embedding_length_per_layer_input"),
        opt_u64(g, arch, "attention.indexer.head_count"),
        opt_u64(g, arch, "attention.indexer.key_length"),
        opt_u64(g, arch, "attention.indexer.top_k"),
        layers, info.q_gate, info.k_interleave, info.aliases, phys_layer,
    )
    nk, nv = config.ssm_n_group, config.ssm_dt_rank
    has_delta && !(nk > 0 && nv > 0 && nv % nk == 0 && config.ssm_d_inner % nv == 0) &&
        error("bad ssm dims: group_count $nk, time_step_rank $nv, inner_size $(config.ssm_d_inner)")
    return config
end

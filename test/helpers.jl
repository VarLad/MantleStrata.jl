using InferStrata

function push_u8!(b::Vector{UInt8}, x::UInt8); push!(b, x); b; end
function push_u32!(b::Vector{UInt8}, x::UInt32); b; append!(b, reinterpret(UInt8, [x])); b; end
function push_u64!(b::Vector{UInt8}, x::UInt64); b; append!(b, reinterpret(UInt8, [x])); b; end
function wstr!(b, s::String)
    push_u64!(b, UInt64(ncodeunits(s)))
    append!(b, Vector{UInt8}(codeunits(s)))
    b
end
function kv_u32!(b, k, v); wstr!(b, k); push_u32!(b, UInt32(4)); push_u32!(b, UInt32(v)); end
function kv_i32!(b, k, v); wstr!(b, k); push_u32!(b, UInt32(5)); push_u32!(b, reinterpret(UInt32, Int32(v))); end
function kv_f32!(b, k, v); wstr!(b, k); push_u32!(b, UInt32(6)); push_u32!(b, reinterpret(UInt32, Float32(v))); end
function kv_str!(b, k, v); wstr!(b, k); push_u32!(b, UInt32(8)); wstr!(b, v); end
function kv_arr_u32!(b, k, vals)
    wstr!(b, k); push_u32!(b, UInt32(9)); push_u32!(b, UInt32(4)); push_u64!(b, UInt64(length(vals)))
    for v in vals; push_u32!(b, UInt32(v)); end
end
function kv_arr_f32!(b, k, vals)
    wstr!(b, k); push_u32!(b, UInt32(9)); push_u32!(b, UInt32(6)); push_u64!(b, UInt64(length(vals)))
    for v in vals; push_u32!(b, reinterpret(UInt32, Float32(v))); end
end
function kv_arr_str!(b, k, vals)
    wstr!(b, k); push_u32!(b, UInt32(9)); push_u32!(b, UInt32(8)); push_u64!(b, UInt64(length(vals)))
    for v in vals; wstr!(b, v); end
end

# tensors entries: (name, dims, ty, bytes) where ty=0 F32 expects bytes from values; or (name, dims, Float32 vec)
function write_gguf(path, kvs::Vector{Pair}, tensors)
    kv = UInt8[]
    for (k, v) in kvs
        typ, val = v
        typ == :u32 && kv_u32!(kv, k, val)
        typ == :f32 && kv_f32!(kv, k, val)
        typ == :str && kv_str!(kv, k, val)
        typ == :arr_u32 && kv_arr_u32!(kv, k, val)
        typ == :arr_f32 && kv_arr_f32!(kv, k, val)
        typ == :arr_str && kv_arr_str!(kv, k, val)
    end
    hdr = UInt8[]
    append!(hdr, Vector{UInt8}(codeunits("GGUF")))
    push_u32!(hdr, UInt32(3))
    push_u64!(hdr, UInt64(length(tensors)))
    push_u64!(hdr, UInt64(length(kvs)))
    append!(hdr, kv)
    data = UInt8[]
    for t in tensors
        name, dims = t[1], t[2]
        ty = length(t) >= 3 && t[3] != 0 ? Int(t[3]) : 0
        raw = if ty == 0
            vals = length(t) >= 4 && !(t[4] isa UInt8) ? Float32.(t[4]) : zeros(Float32, prod(dims))
            reinterpret(UInt8, vals)
        else
            Vector{UInt8}(t[4])
        end
        while mod(length(data), 32) != 0; push!(data, UInt8(0)); end
        off = length(data)
        wstr!(hdr, name)
        push_u32!(hdr, UInt32(length(dims)))
        for d in dims; push_u64!(hdr, UInt64(d)); end
        push_u32!(hdr, UInt32(ty))
        push_u64!(hdr, UInt64(off))
        append!(data, raw)
    end
    while mod(length(hdr), 32) != 0; push!(hdr, UInt8(0)); end
    open(path, "w") do io
        write(io, hdr)
        write(io, data)
    end
    return path
end

function lcg_values(seed::Integer, n::Int; scale=1.0f0, bias=0.0f0, wrap::Bool=true)
    vals = Vector{Float32}(undef, n)
    s = UInt32(seed)
    sc = Float32(scale); bi = Float32(bias)
    for i in 1:n
        s = s * 1664525 + 1013904223
        u = Float32((s >> 8) & 0xffffff) / Float32(1 << 24) * 2.0f0 - 1.0f0
        vals[i] = bi + sc * u
    end
    return vals
end

function build_synthetic_qwen4(path; qsa=false, moe=false, ple=false, mtp=false, tokenizer=false, mrope=false, n_layer=2,
                               n_vocab=tokenizer ? 262 : 32, n_embd=64, n_ff=128, n_head=4, n_head_kv=2,
                               head_dim=64, rope_dim=64, hc=4, hc_rank=64,
                               ssm_inner=128, ssm_state=64, ssm_groups=2, ssm_rank=2, ssm_conv=4,
                               n_expert=4, n_used=2, ctx=128)
    if qsa
        n_head = 16; head_dim = 64
    end
    channels = ssm_inner + 2 * ssm_groups * ssm_state
    kvs = Pair[]
    push!(kvs, "general.architecture" => (:str, "qwen4exp"))
    push!(kvs, "qwen4exp.block_count" => (:u32, n_layer + (mtp ? 1 : 0)))
    if mtp
        push!(kvs, "qwen4exp.nextn_predict_layers" => (:u32, 1))
    end
    push!(kvs, "qwen4exp.context_length" => (:u32, ctx))
    push!(kvs, "qwen4exp.embedding_length" => (:u32, n_embd))
    push!(kvs, "qwen4exp.feed_forward_length" => (:u32, n_ff))
    push!(kvs, "qwen4exp.attention.head_count" => (:u32, n_head))
    push!(kvs, "qwen4exp.attention.head_count_kv" => (:u32, n_head_kv))
    push!(kvs, "qwen4exp.attention.key_length" => (:u32, head_dim))
    push!(kvs, "qwen4exp.rope.dimension_count" => (:u32, rope_dim))
    push!(kvs, "qwen4exp.rope.freq_base" => (:f32, 10000.0))
    push!(kvs, "qwen4exp.attention.layer_norm_rms_epsilon" => (:f32, 1e-6))
    push!(kvs, "qwen4exp.full_attention_interval" => (:u32, 2))
    push!(kvs, "qwen4exp.ssm.inner_size" => (:u32, ssm_inner))
    push!(kvs, "qwen4exp.ssm.state_size" => (:u32, ssm_state))
    push!(kvs, "qwen4exp.ssm.group_count" => (:u32, ssm_groups))
    push!(kvs, "qwen4exp.ssm.time_step_rank" => (:u32, ssm_rank))
    push!(kvs, "qwen4exp.ssm.conv_kernel" => (:u32, ssm_conv))
    push!(kvs, "qwen4exp.hyper_connection.count" => (:u32, hc))
    push!(kvs, "qwen4exp.hyper_connection.low_rank" => (:u32, hc_rank))
    if moe
        push!(kvs, "qwen4exp.expert_count" => (:u32, n_expert))
        push!(kvs, "qwen4exp.expert_used_count" => (:u32, n_used))
        push!(kvs, "qwen4exp.expert_feed_forward_length" => (:u32, n_ff))
        push!(kvs, "qwen4exp.expert_shared_feed_forward_length" => (:u32, n_ff))
    end
    if ple
        ne = n_embd ÷ 2
        push!(kvs, "qwen4exp.embedding_length_per_layer_input" => (:u32, ne))
        push!(kvs, "qwen4exp.ple.heads_per_ngram" => (:u32, 1))
        push!(kvs, "qwen4exp.ple.ngram_size" => (:u32, 3))
        push!(kvs, "qwen4exp.ple.conv_kernel" => (:u32, 4))
        push!(kvs, "qwen4exp.ple.layer_multipliers" => (:arr_u32, [1, 3, 5]))
        push!(kvs, "qwen4exp.ple.head_offsets" => (:arr_u32, [0, 8]))
        push!(kvs, "qwen4exp.ple.head_vocab_sizes" => (:arr_u32, [8, 8]))
        push!(kvs, "qwen4exp.ple.eos_token_id" => (:u32, 0))
    end
    if mrope
        push!(kvs, "qwen4exp.rope.dimension_sections" => (:arr_u32, [11,11,10,0]))
    end
    if tokenizer
        b2c = InferStrata.GPT2_B2C
        toks = String[string(b2c[b+1]) for b in 0:255]
        append!(toks, ["<|im_start|>","<|im_end|>","<|endoftext|>","<|vision_start|>","<|vision_end|>","<|image_pad|>"])
        types = vcat(fill(1,256), fill(3,6))
        push!(kvs, "tokenizer.ggml.model" => (:str, "gpt2"))
        push!(kvs, "tokenizer.ggml.pre" => (:str, "qwen4"))
        push!(kvs, "tokenizer.ggml.tokens" => (:arr_str, toks))
        push!(kvs, "tokenizer.ggml.merges" => (:arr_str, String[]))
        push!(kvs, "tokenizer.ggml.token_type" => (:arr_u32, types))
        push!(kvs, "tokenizer.ggml.eos_token_id" => (:u32, 257))
        push!(kvs, "tokenizer.ggml.add_bos_token" => (:u32, 0))
        push!(kvs, "tokenizer.chat_template" => (:str, "Reasoning effort is set to <think> content"))
    end
    if qsa
        push!(kvs, "qwen4exp.attention.indexer.head_count" => (:u32, 4))
        push!(kvs, "qwen4exp.attention.indexer.key_length" => (:u32, 128))
        push!(kvs, "qwen4exp.attention.indexer.top_k" => (:u32, 8))
    end
    tensors = Any[]
    seed = UInt32(42)
    function add(name, dims; scale=0.1f0, bias=0.0f0)
        n = prod(Int.(dims))
        seed += 7
        push!(tensors, (name, collect(dims), 0, lcg_values(seed, n; scale=scale, bias=bias)))
    end
    add("token_embd.weight", [n_embd, n_vocab]; scale=0.25)
    add("output.weight", [n_embd, n_vocab]; scale=0.2)
    add("output_hc_norm.weight", [hc * n_embd]; scale=0.05, bias=1.0)
    add("output_hc_down.weight", [hc * n_embd, hc_rank]; scale=0.08)
    add("output_hc_up.weight", [hc_rank, hc * n_embd]; scale=0.08)
    if ple
        add("per_layer_token_embd.weight", [n_embd ÷ 2, 16]; scale=0.2)
    end
    for il in 0:(n_layer + (mtp ? 0 : -1))
        for site in ("hc_attn", "hc_ffn")
            add("blk.$il.$(site)_norm.weight", [hc * n_embd]; scale=0.05, bias=1.0)
            add("blk.$il.$(site)_down.weight", [hc * n_embd, hc_rank]; scale=0.08)
            add("blk.$il.$(site)_up.weight", [hc_rank, hc * n_embd]; scale=0.08)
            add("blk.$il.$(site)_inject.weight", [hc * n_embd, hc]; scale=0.08)
        end
        if il == 0 && n_layer >= 2
            add("blk.$il.attn_qkv.weight", [n_embd, channels]; scale=0.1)
            add("blk.$il.attn_gate.weight", [n_embd, ssm_inner]; scale=0.1)
            add("blk.$il.ssm_alpha.weight", [n_embd, ssm_rank]; scale=0.1)
            add("blk.$il.ssm_beta.weight", [n_embd, ssm_rank]; scale=0.1)
            add("blk.$il.ssm_conv1d.weight", [ssm_conv, channels]; scale=0.15)
            add("blk.$il.ssm_dt.bias", [ssm_rank]; scale=0.1)
            add("blk.$il.ssm_a", [ssm_rank]; scale=0.1, bias=-0.5f0)
            add("blk.$il.ssm_norm.weight", [ssm_state]; scale=0.05, bias=1.0)
            add("blk.$il.ssm_out.weight", [ssm_inner, n_embd]; scale=0.1)
        else
            if qsa
                add("blk.$il.indexer.k_proj.weight", [n_embd, 128]; scale=0.1)
                add("blk.$il.indexer.q_proj.weight", [n_embd, 512]; scale=0.1)
                add("blk.$il.indexer.k_norm.weight", [128]; scale=0.05, bias=1.0)
                add("blk.$il.indexer.q_norm.weight", [128]; scale=0.05, bias=1.0)
            end
            add("blk.$il.attn_q.weight", [n_embd, 2 * n_head * head_dim]; scale=0.1)
            add("blk.$il.attn_k.weight", [n_embd, n_head_kv * head_dim]; scale=0.1)
            add("blk.$il.attn_v.weight", [n_embd, n_head_kv * head_dim]; scale=0.1)
            add("blk.$il.attn_q_norm.weight", [head_dim]; scale=0.05, bias=1.0)
            add("blk.$il.attn_k_norm.weight", [head_dim]; scale=0.05, bias=1.0)
            add("blk.$il.attn_output.weight", [n_head * head_dim, n_embd]; scale=0.1)
        end
        if moe
            add("blk.$il.ffn_gate_inp.weight", [n_embd, n_expert]; scale=0.1)
            add("blk.$il.ffn_gate_exps.weight", [n_embd, n_ff, n_expert]; scale=0.1)
            add("blk.$il.ffn_up_exps.weight", [n_embd, n_ff, n_expert]; scale=0.1)
            add("blk.$il.ffn_down_exps.weight", [n_ff, n_embd, n_expert]; scale=0.1)
            add("blk.$il.ffn_gate_shexp.weight", [n_embd, n_ff]; scale=0.1)
            add("blk.$il.ffn_up_shexp.weight", [n_embd, n_ff]; scale=0.1)
            add("blk.$il.ffn_down_shexp.weight", [n_ff, n_embd]; scale=0.1)
            add("blk.$il.ffn_gate_inp_shexp.weight", [n_embd, 1]; scale=0.1)
        else
            add("blk.$il.ffn_gate.weight", [n_embd, n_ff]; scale=0.1)
            add("blk.$il.ffn_up.weight", [n_embd, n_ff]; scale=0.1)
            add("blk.$il.ffn_down.weight", [n_ff, n_embd]; scale=0.1)
        end
        if ple && il == min(1, n_layer - 1)
            ne = n_embd ÷ 2
            d = hc * n_embd
            add("blk.$il.ple_key.weight", [n_embd, d]; scale=0.1)
            add("blk.$il.ple_value.weight", [n_embd, n_embd]; scale=0.1)
            add("blk.$il.ple_norm_key.weight", [d]; scale=0.05, bias=1.0)
            add("blk.$il.ple_norm_query.weight", [d]; scale=0.05, bias=1.0)
            add("blk.$il.ple_norm_conv.weight", [d]; scale=0.05, bias=1.0)
            add("blk.$il.ple_conv1d.weight", [4, d]; scale=0.1)
        end
        if mtp && il == n_layer
            add("blk.$il.nextn.enorm.weight", [n_embd]; scale=0.05, bias=1.0)
            add("blk.$il.nextn.hnorm.weight", [hc * n_embd]; scale=0.05, bias=1.0)
            add("blk.$il.nextn.eh_proj.weight", [2 * n_embd, n_embd]; scale=0.08)
            for part in ("norm", "down", "up")
                add("blk.$il.nextn.hc_head_$(part).weight",
                    part == "norm" ? [hc * n_embd] : (part == "down" ? [hc * n_embd, hc_rank] : [hc_rank, hc * n_embd]); scale=0.08)
            end
        end
    end
    write_gguf(path, kvs, tensors)
end

# Plain attention fixture to exercise the workspace independently of model downloads.
function build_dense_qwen3(path)
    kv = Pair["general.architecture" => (:str, "qwen3"),
              "qwen3.attention.layer_norm_rms_epsilon" => (:f32, 1f-6)]
    for (name, value) in (("block_count", 1), ("embedding_length", 64),
                           ("attention.head_count", 2), ("attention.head_count_kv", 1),
                           ("feed_forward_length", 128), ("context_length", 64))
        push!(kv, "qwen3." * name => (:u32, value))
    end
    tensors = Any[]
    function add(name, dims)
        data = lcg_values(42 + length(tensors), prod(dims); scale=0.1,
                          bias=length(dims) == 1 ? 1 : 0)
        push!(tensors, (name * ".weight", dims, 0, data))
    end
    add("token_embd", [64, 32])
    add("output_norm", [64])
    for (name, dims) in (("attn_norm", [64]), ("post_attention_norm", [64]),
                         ("attn_q_norm", [32]), ("attn_k_norm", [32]),
                         ("attn_q", [64,64]), ("attn_k", [64,32]), ("attn_v", [64,32]),
                         ("attn_output", [64,64]), ("ffn_gate", [64,128]),
                         ("ffn_up", [64,128]), ("ffn_down", [128,64]))
        add("blk.0." * name, dims)
    end
    write_gguf(path, kv, tensors)
end

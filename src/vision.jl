# Qwen3-VL (qwen3vl_merger) mmproj loading, CPU vision encoder, image preprocessing,
# and prompt expansion/feeding for Qwen4 (text + image tokens).

using Base64

struct ClipConfig
    projector_type::String
    n_embd::Int
    n_head::Int
    n_head_kv::Int
    d_head::Int
    n_layer::Int
    n_ff::Int
    image_size::Int
    patch_size::Int
    n_merge::Int
    eps::Float32
    projection_dim::Int
    image_mean::NTuple{3,Float32}
    image_std::NTuple{3,Float32}
    ffn::Symbol # :gelu, :gelu_erf, :gelu_quick, :silu
    image_min_pixels::Int
    image_max_pixels::Int
    rope_theta::Float32
end

merge_align(c::ClipConfig) = c.patch_size * c.n_merge

struct ClipModel
    g::GGUF
    cfg::ClipConfig
end

function clip_cfg_from_gguf(g::GGUF)
    pt = gget(g, "clip.projector_type")
    pt === nothing && (pt = gget(g, "clip.vision.projector_type"))
    projector_type = as_str(pt)
    projector_type === nothing && error("missing clip.projector_type")
    projector_type == "qwen3vl_merger" ||
        error("projector type '$projector_type' is not implemented (only qwen3vl_merger for Qwen4)")
    u(k) = begin
        v = gget(g, "clip.vision.$k")
        v === nothing && error("clip.vision.$k missing")
        x = as_u64(v)
        x === nothing && error("clip.vision.$k is not an integer")
        Int(x)
    end
    ou(k, default) = begin
        v = gget(g, "clip.vision.$k")
        v === nothing ? default : something(as_u64(v), default)
    end
    n_embd = u("embedding_length")
    n_head = u("attention.head_count")
    n_head_kv = ou("attention.head_count_kv", n_head)
    n_layer = u("block_count")
    n_ff = u("feed_forward_length")
    image_size = u("image_size")
    patch_size = u("patch_size")
    n_merge = ou("spatial_merge_size", 2)
    projection_dim = u("projection_dim")
    epsv = gget(g, "clip.vision.attention.layer_norm_epsilon")
    eps = as_f32(epsv) === nothing ? error("clip.vision.attention.layer_norm_epsilon missing") : Float32(as_f32(epsv))
    arr3(k) = begin
        a = as_arr(gget(g, "clip.vision.$k"))
        a === nothing && error("clip.vision.$k missing")
        length(a) >= 3 || error("clip.vision.$k has too few entries")
        (Float32(as_f32(a[1])), Float32(as_f32(a[2])), Float32(as_f32(a[3])))
    end
    mean = arr3("image_mean"); std = arr3("image_std")
    use_gelu = as_bool(gget(g, "clip.use_gelu")) === true
    use_silu = as_bool(gget(g, "clip.use_silu")) === true
    ffn = use_gelu ? :gelu : (use_silu ? :silu : :gelu_quick)
    patch_area = patch_size * patch_size * n_merge * n_merge
    min_tok = 8; max_tok = 4096
    envtok(k) = begin
        s = get(ENV, k, "")
        try v = parse(Int, strip(s)); v > 0 ? v : nothing catch nothing end
    end
    impv = gget(g, "clip.vision.image_min_pixels")
    isp = gget(g, "clip.vision.image_max_pixels")
    min_pixels = if envtok("STRATA_IMAGE_MIN_TOKENS") !== nothing
        envtok("STRATA_IMAGE_MIN_TOKENS") * patch_area
    elseif impv !== nothing && as_u64(impv) !== nothing
        Int(as_u64(impv))
    else
        min_tok * patch_area
    end
    max_pixels = if envtok("STRATA_IMAGE_MAX_TOKENS") !== nothing
        max(envtok("STRATA_IMAGE_MAX_TOKENS") * patch_area, min_pixels)
    elseif isp !== nothing && as_u64(isp) !== nothing
        Int(as_u64(isp))
    else
        max_tok * patch_area
    end
    d_head = n_head > 0 ? n_embd ÷ n_head : 0
    n_head == 0 || n_embd % n_head == 0 || error("clip: embedding_length not divisible by head_count")
    return ClipConfig(projector_type, n_embd, n_head, n_head_kv, d_head, n_layer, n_ff,
        image_size, patch_size, n_merge, eps, projection_dim, mean, std, ffn,
        min_pixels, max_pixels, 10000.0f0)
end

function clip_model_open(path::String)
    g = open_gguf(path)
    arch = as_str(gget(g, "general.architecture"))
    typ = as_str(gget(g, "general.type"))
    embedded = gget(g, "clip.vision.embedding_length") !== nothing
    if !embedded
        arch == "clip" || error("$path: not a CLIP projector (architecture $arch)")
        typ == "mmproj" || error("$path: general.type is not mmproj")
    end
    return ClipModel(g, clip_cfg_from_gguf(g))
end

function find_mmproj_sibling(modelpath::String)
    dir = dirname(abspath(modelpath))
    found = Any[]
    for f in readdir(dir; join = true)
        b = basename(f)
        (startswith(b, "mmproj") || occursin("-mmproj", b) || occursin("mmproj-", b)) || continue
        endswith(lowercase(b), ".gguf") || continue
        try
            c = clip_model_open(f)
            push!(found, (f, c))
        catch
        end
    end
    isempty(found) && return nothing
    # Prefer closest to model name or first by name.
    sort!(found; by = x -> x[1])
    return found[1]
end

function clip_tensor(cm::ClipModel, name::String; cols::Union{Nothing,Int}=nothing)
    t = get(cm.g.tensors, name, nothing)
    t === nothing && error("missing vision tensor $name")
    ty = ggmltype(Int(t.ty))
    c = cols === nothing ? Int(t.dims[1]) : cols
    total = prod(Int.(t.dims))
    total % c == 0 || error("tensor $name: $total elements not divisible by cols $c")
    rows = total ÷ c
    # Rust Tensor cols=dims[0]; our GGUF dims first dim is input width (cols), no override needed.
    if cols === nothing
        c0 = Int(t.dims[1])
    end
    return Tensor(ty, Int(t.dims[1]), rows, 1.0f0, cm.g, t.file, abs_offset(cm.g, t), nothing)
end

clip_has(cm::ClipModel, name::String) = haskey(cm.g.tensors, name)
clip_f32(cm::ClipModel, name::String) = tensor_to_f32(get_tensor_from_g(cm.g, name))

function get_tensor_from_g(g::GGUF, name::String)
    ti = get(g.tensors, name, nothing)
    ti === nothing && error("missing tensor $name")
    ty = ggmltype(Int(ti.ty))
    cols = Int(ti.dims[1])
    rows = 1
    for i in 2:length(ti.dims); rows *= Int(ti.dims[i]); end
    return Tensor(ty, cols, rows, 1.0f0, g, ti.file, abs_offset(g, ti), nothing)
end

# For conv weights stored 4-D [kx,ky,c,out]: build Tensor view with cols=patch_area and rows=out by overriding dimensions.
function clip_tensor_as(cm::ClipModel, name::String, cols::Int)
    ti = get(cm.g.tensors, name, nothing)
    ti === nothing && error("missing vision tensor $name")
    ty = ggmltype(Int(ti.ty))
    total = prod(Int.(ti.dims))
    total % cols == 0 || error("tensor $name: $total elements not divisible by cols $cols")
    rows = total ÷ cols
    # Data layout in GGUF is row-major with row length dims[1] = original cols; overriding cols requires
    # dequantizing rows of original width. In practice conv weights are F32/BF16/F16 (element block=1), so
    # row_bytes is per-value; treat as rows of `cols` values directly.
    rb_orig = row_bytes(ty, Int(ti.dims[1]))
    rb_new = row_bytes(ty, cols)
    if rb_new * rows != rb_orig * prod(Int.(ti.dims[2:end]))
        error("clip_tensor_as: cannot reinterpret $name with cols=$cols")
    end
    return Tensor(ty, cols, rows, 1.0f0, cm.g, ti.file, abs_offset(cm.g, ti), nothing)
end

# --- image loading (ffmpeg/ffprobe based) ---
function _image_dims_bytes(bytes::Vector{UInt8})
    tmp = tempname() * ".img"
    write(tmp, bytes)
    try
        out = read(`ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=, $tmp`)
        line = strip(String(out))
        parts = split(line, ',')
        length(parts) >= 2 || error("ffprobe failed to read image dimensions")
        return parse(Int, parts[1]), parse(Int, parts[2])
    finally
        rm(tmp; force=true)
    end
end

function _decode_image_bytes(bytes::Vector{UInt8}, w::Int, h::Int)
    tmp = tempname() * ".img"; write(tmp, bytes)
    try
        out = read(`ffmpeg -v error -i $tmp -f rawvideo -pix_fmt rgb24 -`)
        length(out) == w * h * 3 || error("ffmpeg decoded $(length(out)) bytes, expected $(w*h*3) for $(w)x$(h)")
        return out
    finally
        rm(tmp; force=true)
    end
end

function load_image(src::String)
    bytes = if startswith(src, "data:")
        comma = findfirst(',', src)
        comma === nothing && error("data URL without comma")
        meta = src[1:prevind(src, comma)]
        occursin(";base64", meta) || error("only base64 data URLs supported")
        base64decode(src[nextind(src, comma):end])
    elseif startswith(src, "http://") || startswith(src, "https://")
        error("remote image download is not implemented; use a local path or data URL")
    else
        read(src)
    end
    w, h = _image_dims_bytes(bytes)
    raw = _decode_image_bytes(bytes, w, h)
    return (width=w, height=h, rgb=raw)
end

struct PreprocessedImage
    width::Int
    height::Int
    rgb::Vector{Float32}
end

# --- resize / preprocessing ---
_rnd_away(x::Float64) = x >= 0 ? floor(x + 0.5) : ceil(x - 0.5)

function smart_resize(width::Int, height::Int, align::Int, min_pixels::Int, max_pixels::Int)
    (width == 0 || height == 0) && return (max(align, 1), max(align, 1))
    align = max(align, 1)
    round_by(x) = max(Int(_rnd_away(x / align)), 1) * align
    ceil_by(x) = max(Int(ceil(x / align)), 1) * align
    floor_by(x) = max(Int(floor(x / align)), 1) * align
    hb = max(round_by(Float64(height)), align)
    wb = max(round_by(Float64(width)), align)
    if hb * wb > max_pixels
        beta = sqrt((Float64(height) * Float64(width)) / max_pixels)
        hb = max(floor_by(Float64(height) / beta), align)
        wb = max(floor_by(Float64(width) / beta), align)
    elseif hb * wb < min_pixels
        beta = sqrt(Float64(min_pixels) / (Float64(height) * Float64(width)))
        hb = ceil_by(Float64(height) * beta)
        wb = ceil_by(Float64(width) * beta)
    end
    return (wb, hb)
end

function resize_bilinear_rgb(src::Vector{UInt8}, sw::Int, sh::Int, width::Int, height::Int)
    (sw == width && sh == height) && return copy(src)
    (width == 0 || height == 0) && return zeros(UInt8, width * height * 3)
    dst = Vector{UInt8}(undef, width * height * 3)
    xr = width > 1 ? Float32(sw - 1) / Float32(width - 1) : 0.0f0
    yr = height > 1 ? Float32(sh - 1) / Float32(height - 1) : 0.0f0
    for y in 0:(height - 1)
        py = Float32(y) * yr
        y0 = min(Int(floor(py)), sh - 1); y1 = min(y0 + 1, sh - 1); yf = py - Float32(y0)
        for x in 0:(width - 1)
            px = Float32(x) * xr
            x0 = min(Int(floor(px)), sw - 1); x1 = min(x0 + 1, sw - 1); xf = px - Float32(x0)
            for c in 0:2
                i00 = (y0 * sw + x0) * 3 + c + 1
                i10 = (y0 * sw + x1) * 3 + c + 1
                i01 = (y1 * sw + x0) * 3 + c + 1
                i11 = (y1 * sw + x1) * 3 + c + 1
                top = Float32(src[i00]) * (1 - xf) + Float32(src[i10]) * xf
                bot = Float32(src[i01]) * (1 - xf) + Float32(src[i11]) * xf
                v = _rnd_away(Float64(top * (1 - yf) + bot * yf))
                dst[(y * width + x) * 3 + c + 1] = UInt8(clamp(v, 0.0, 255.0))
            end
        end
    end
    return dst
end

function preprocess_img(cm::ClipModel, img)
    c = cm.cfg
    (w, h) = smart_resize(img.width, img.height, merge_align(c), c.image_min_pixels, c.image_max_pixels)
    resized = resize_bilinear_rgb(img.rgb, img.width, img.height, w, h)
    rgb = Vector{Float32}(undef, length(resized))
    for i in eachindex(resized)
        ch = mod(i - 1, 3)
        rgb[i] = (Float32(resized[i]) / 255.0f0 - c.image_mean[ch + 1]) / c.image_std[ch + 1]
    end
    return PreprocessedImage(w, h, rgb)
end

function resize_bilinear_antialias_f32(src::Vector{Float32}, n_embd::Int, sw::Int, sh::Int, dw::Int, dh::Int)
    dst = zeros(Float32, n_embd * dw * dh)
    (sw == dw && sh == dh) && (copyto!(dst, src); return dst)
    sf0 = Float32(dw) / Float32(sw); sf1 = Float32(dh) / Float32(sh)
    off = 0.5f0
    sup0 = max(1.0f0, 1.0f0 / sf0); inv0 = 1.0f0 / sup0
    sup1 = max(1.0f0, 1.0f0 / sf1); inv1 = 1.0f0 / sup1
    tri(x) = max(1.0f0 - abs(x), 0.0f0)
    for y in 0:(dh - 1)
        yf = (Float32(y) + off) / sf1
        ymin = max(Int(floor(yf - sup1 + off)), 0)
        ymax = min(Int(floor(yf + sup1 + off)), sh)
        for x in 0:(dw - 1)
            xf = (Float32(x) + off) / sf0
            xmin = max(Int(floor(xf - sup0 + off)), 0)
            xmax = min(Int(floor(xf + sup0 + off)), sw)
            wsum = 0.0f0
            pixels = Tuple{Int,Float32}[]
            for sy in ymin:(ymax - 1)
                wy = tri((Float32(sy) - yf + off) * inv1)
                for sx in xmin:(xmax - 1)
                    wx = tri((Float32(sx) - xf + off) * inv0)
                    w = wx * wy
                    if w > 0
                        push!(pixels, (sx + sw * sy, w)); wsum += w
                    end
                end
            end
            doff = x + dw * y
            wsum <= 0 && continue
            for ch in 0:(n_embd - 1)
                val = 0.0f0
                for (idx, w) in pixels
                    val += src[ch + n_embd * idx + 1] * w
                end
                dst[ch + n_embd * doff + 1] = val / wsum
            end
        end
    end
    return dst
end

# --- vision math helpers ---
vision_gelu(x::Float32) = 0.5f0 * x * (1.0f0 + tanh(0.79788456f0 * x * (1.0f0 + 0.044715f0 * x * x)))
vision_gelu_quick(x::Float32) = x * (1.0f0 / (1.0f0 + exp(-1.702f0 * x)))
vision_erf(x::Float32) = begin
    t = 1.0f0 / (1.0f0 + 0.3275911f0 * abs(x))
    y = 1.0f0 - (((((1.0614054f0 * t - 1.4531521f0) * t) + 1.421413741f0) * t - 0.284496736f0) * t + 0.254829592f0) * t * exp(-x * x)
    x >= 0 ? y : -y
end
vision_gelu_erf(x::Float32) = 0.5f0 * x * (1.0f0 + vision_erf(x / sqrt(2.0f0)))
vision_activate(kind::Symbol, x::Float32) =
    kind == :gelu ? vision_gelu(x) : kind == :gelu_erf ? vision_gelu_erf(x) :
    kind == :silu ? silu(x) : vision_gelu_quick(x)

function vision_layer_norm_all(x::Vector{Float32}, n::Int, w::Vector{Float32}, b::Vector{Float32}, eps::Float32)
    rows = length(x) ÷ n
    out = Vector{Float32}(undef, length(x))
    for r in 0:(rows - 1)
        off = r * n
        s = 0.0f0
        @inbounds for i in 1:n; s += x[off + i]; end
        mean = s / Float32(n)
        vs = 0.0f0
        @inbounds for i in 1:n; d = x[off + i] - mean; vs += d * d; end
        inv = 1.0f0 / sqrt(vs / Float32(n) + eps)
        @inbounds for i in 1:n
            out[off + i] = (x[off + i] - mean) * inv * w[i] + b[i]
        end
    end
    return out
end

# w has cols input, rows output; x has n token rows; out token-major n x rows.
function vision_matmul!(w::Tensor, x::Vector{Float32}, n::Int, out::Vector{Float32}; bias::Union{Nothing,Vector{Float32}}=nothing)
    w.cols * n == length(x) || error("vision matmul shape")
    w.rows * n == length(out) || error("vision matmul out shape")
    rowbuf = Vector{Float32}(undef, w.cols)
    for r in 0:(w.rows - 1)
        tensor_dequant_row!(w, r, rowbuf)
        for t in 0:(n - 1)
            s = 0.0f0
            xo = t * w.cols
            @inbounds @simd for c in 1:w.cols
                s += rowbuf[c] * x[xo + c]
            end
            if bias !== nothing
                s += bias[r + 1]
            end
            out[t * w.rows + r + 1] = s
        end
    end
    return out
end

function vision_rope_head!(x::AbstractVector{Float32}, off::Int, py::Int, px::Int, base::Float32)
    d = length(x) - off + 1
    # called with view of head and d=head_dim; compute from length
    return
end

function vision_rope_head!(a::AbstractVector{Float32}, py::Int, px::Int, base::Float32)
    d = length(a)
    half = d ÷ 2
    sect = half ÷ 2
    theta_scale = Float32(base)^(-2.0f0 / Float32(half))
    @inbounds for i in 0:(half - 1)
        pos, loc = i < sect ? (py, i) : (px, i - sect)
        theta = Float32(pos) * (theta_scale^loc)
        s = sin(theta); c = cos(theta)
        x0 = a[i + 1]; x1 = a[i + half + 1]
        a[i + 1] = x0 * c - x1 * s
        a[i + half + 1] = x0 * s + x1 * c
    end
    return
end

function vision_attention(q::Vector{Float32}, k::Vector{Float32}, v::Vector{Float32}, n::Int,
                          nh::Int, hd::Int, scale::Float32)
    e = nh * hd
    out = Vector{Float32}(undef, n * e)
    sc = Vector{Float32}(undef, n)
    for t in 0:(n - 1)
        for h in 0:(nh - 1)
            qoff = t * e + h * hd
            for s in 0:(n - 1)
                soff = s * e + h * hd
                dot = 0.0f0
                @inbounds @simd for j in 0:(hd - 1)
                    dot += q[qoff + j + 1] * k[soff + j + 1]
                end
                sc[s + 1] = dot * scale
            end
            softmax!(sc)
            ooff = t * e + h * hd
            for j in 0:(hd - 1)
                out[ooff + j + 1] = 0.0f0
            end
            for s in 0:(n - 1)
                w = sc[s + 1]
                soff = s * e + h * hd
                @inbounds @simd for j in 0:(hd - 1)
                    out[ooff + j + 1] += w * v[soff + j + 1]
                end
            end
        end
    end
    return out
end

function merge_shape(c::ClipConfig, img::PreprocessedImage)
    align = merge_align(c)
    (img.width % align == 0 && img.height % align == 0) ||
        error("image $(img.width)x$(img.height) is not aligned to $align")
    nx = img.width ÷ c.patch_size; ny = img.height ÷ c.patch_size
    mx = c.n_merge > 1 ? nx ÷ c.n_merge : nx
    my = c.n_merge > 1 ? ny ÷ c.n_merge : ny
    (mx > 0 && my > 0) || error("image too small for merge")
    return nx, ny, mx, my
end

function clip_count_tokens(c::ClipConfig, width::Int, height::Int)
    align = merge_align(c)
    (w, h) = smart_resize(width, height, align, c.image_min_pixels, c.image_max_pixels)
    nx = w ÷ align; ny = h ÷ align
    (nx > 0 && ny > 0) || error("image resized too small")
    return nx, ny
end

function qwen3vl_patch_embed(cm::ClipModel, img::PreprocessedImage)
    c = cm.cfg
    (npx, npy, mx, my) = merge_shape(c, img)
    npatches = npx * npy
    n_embd = c.n_embd
    patch_area = c.patch_size * c.patch_size * 3
    wj0 = clip_tensor_as(cm, "v.patch_embd.weight", patch_area)
    w0 = tensor_to_f32(wj0)
    has1 = clip_has(cm, "v.patch_embd.weight.1")
    w1 = has1 ? tensor_to_f32(clip_tensor_as(cm, "v.patch_embd.weight.1", patch_area)) : w0
    bias = clip_has(cm, "v.patch_embd.bias") ? clip_f32(cm, "v.patch_embd.bias") : zeros(Float32, n_embd)
    x = Vector{Float32}(undef, npatches * n_embd)
    patch = Vector{Float32}(undef, patch_area)
    for q in 0:(npatches - 1)
        px = q % npx; py = q ÷ npx
        for ky in 0:(c.patch_size - 1), kx in 0:(c.patch_size - 1), ch in 0:2
            idx = ((py * c.patch_size + ky) * img.width + (px * c.patch_size + kx)) * 3 + ch + 1
            patch[kx + c.patch_size * ky + c.patch_size * c.patch_size * ch + 1] = img.rgb[idx]
        end
        xo = q * n_embd
        for o in 0:(n_embd - 1)
            r0 = (o) * patch_area; s = bias[o + 1]
            @inbounds @simd for j in 1:patch_area
                s += w0[r0 + j] * patch[j]
            end
            if has1
                @inbounds @simd for j in 1:patch_area
                    s += w1[r0 + j] * patch[j]
                end
            else
                @inbounds @simd for j in 1:patch_area
                    s += w0[r0 + j] * patch[j]
                end
            end
            x[xo + o + 1] = s
        end
    end
    return x, npx, npy, mx, my
end

function encode_qwen3vl(cm::ClipModel, img::PreprocessedImage)
    c = cm.cfg
    m = c.n_merge
    m > 0 || error("clip: spatial_merge_size is 0")
    x, npx, npy, mx, my = qwen3vl_patch_embed(cm, img)
    npatches = npx * npy; nmerged = mx * my; n = c.n_embd
    pos = clip_f32(cm, "v.position_embd.weight")
    n_per_side = Int(round(sqrt(length(pos) / n)))
    n_per_side * n_per_side * n == length(pos) || error("position_embd not square")
    posr = resize_bilinear_antialias_f32(pos, n, n_per_side, n_per_side, npx, npy)
    for q in 0:(npatches - 1)
        for o in 0:(n - 1)
            x[q * n + o + 1] += posr[o + n * q + 1]
        end
    end
    # reorder 2x2
    reordered = Vector{Float32}(undef, npatches * n)
    for q in 0:(npatches - 1)
        dx = q % m; dy = (q ÷ m) % m; b = q ÷ (m * m)
        w2 = b % mx; h2 = b ÷ mx
        srcq = (h2 * m + dy) * npx + w2 * m + dx
        copyto!(reordered, q * n + 1, x, srcq * n + 1, n)
    end
    x = reordered
    if clip_has(cm, "v.pre_ln.weight")
        x = vision_layer_norm_all(x, n, clip_f32(cm, "v.pre_ln.weight"), clip_f32(cm, "v.pre_ln.bias"), c.eps)
    end
    scale = 1.0f0 / sqrt(Float32(c.d_head))
    for il in 0:(c.n_layer - 1)
        h = vision_layer_norm_all(x, n, clip_f32(cm, "v.blk.$il.ln1.weight"), clip_f32(cm, "v.blk.$il.ln1.bias"), c.eps)
        qkvw = get_tensor_from_g(cm.g, "v.blk.$il.attn_qkv.weight")
        qkvb = clip_f32(cm, "v.blk.$il.attn_qkv.bias")
        qkv = Vector{Float32}(undef, npatches * 3 * n)
        vision_matmul!(qkvw, h, npatches, qkv)
        for t in 0:(npatches - 1)
            for j in 1:(3 * n)
                qkv[t * 3 * n + j] += qkvb[j]
            end
        end
        q = Vector{Float32}(undef, npatches * n)
        k = Vector{Float32}(undef, npatches * n)
        v = Vector{Float32}(undef, npatches * n)
        for t in 0:(npatches - 1)
            rowoff = t * 3 * n
            copyto!(q, t * n + 1, qkv, rowoff + 1, n)
            copyto!(k, t * n + 1, qkv, rowoff + n + 1, n)
            copyto!(v, t * n + 1, qkv, rowoff + 2 * n + 1, n)
        end
        for t in 0:(npatches - 1)
            dx = t % m; dy = (t ÷ m) % m; b = t ÷ (m * m)
            w2 = b % mx; h2 = b ÷ mx
            px = w2 * m + dx; py = h2 * m + dy
            for hh in 0:(c.n_head - 1)
                off = t * n + hh * c.d_head + 1
                vision_rope_head!(view(q, off:(off + c.d_head - 1)), py, px, 10000.0f0)
                vision_rope_head!(view(k, off:(off + c.d_head - 1)), py, px, 10000.0f0)
            end
        end
        att = vision_attention(q, k, v, npatches, c.n_head, c.d_head, scale)
        aout = Vector{Float32}(undef, npatches * n)
        vision_matmul!(get_tensor_from_g(cm.g, "v.blk.$il.attn_out.weight"), att, npatches, aout;
                       bias=clip_f32(cm, "v.blk.$il.attn_out.bias"))
        x .+= aout
        h = vision_layer_norm_all(x, n, clip_f32(cm, "v.blk.$il.ln2.weight"), clip_f32(cm, "v.blk.$il.ln2.bias"), c.eps)
        up = Vector{Float32}(undef, npatches * c.n_ff)
        vision_matmul!(get_tensor_from_g(cm.g, "v.blk.$il.ffn_up.weight"), h, npatches, up;
                       bias=clip_f32(cm, "v.blk.$il.ffn_up.bias"))
        for i in eachindex(up); up[i] = vision_activate(c.ffn, up[i]); end
        down = Vector{Float32}(undef, npatches * n)
        vision_matmul!(get_tensor_from_g(cm.g, "v.blk.$il.ffn_down.weight"), up, npatches, down;
                       bias=clip_f32(cm, "v.blk.$il.ffn_down.bias"))
        x .+= down
    end
    x = vision_layer_norm_all(x, n, clip_f32(cm, "v.post_ln.weight"), clip_f32(cm, "v.post_ln.bias"), c.eps)
    feat = n * m * m
    length(x) == nmerged * feat || error("merge shape mismatch")
    proj0 = Vector{Float32}(undef, nmerged * feat)
    vision_matmul!(get_tensor_from_g(cm.g, "mm.0.weight"), x, nmerged, proj0;
                   bias=clip_f32(cm, "mm.0.bias"))
    for i in eachindex(proj0); proj0[i] = vision_activate(c.ffn, proj0[i]); end
    out = Vector{Float32}(undef, nmerged * c.projection_dim)
    vision_matmul!(get_tensor_from_g(cm.g, "mm.2.weight"), proj0, nmerged, out;
                   bias=clip_f32(cm, "mm.2.bias"))
    return reshape(out, c.projection_dim, nmerged), mx, my
end

# Returns Vector{Vector{Float32}} rows of projection_dim.
function encode_image(cm::ClipModel, img)
    pre = preprocess_img(cm, img)
    (nx, ny) = clip_count_tokens(cm.cfg, pre.width, pre.height)
    outmat, mx, my = encode_qwen3vl(cm, pre)
    length(outmat) == nx * ny * cm.cfg.projection_dim || error("encoder returned wrong size")
    rows = [Vector{Float32}(outmat[:, t]) for t in 1:(nx * ny)]
    return rows, mx, my
end

# --- prompt expansion / feeding ---
struct ImageSpan
    start::Int
    width::Int
    height::Int
end
n_tokens(s::ImageSpan) = s.width * s.height

struct Prompt
    ids::Vector{Int}
    positions::Vector{Vector{Int}}
    images::Vector{ImageSpan}
    next_position::Int
end

function expand_images(ids::Vector{Int}, vision_start::Int, vision_end::Int, image_pad::Int,
                       grids::Vector{Tuple{Int,Int}})
    p = 0
    out_ids = Int[]
    out_pos = Vector{Int}[]
    images = ImageSpan[]
    next_img = 0
    i = 1
    while i <= length(ids)
        id = ids[i]
        if id == vision_start
            next_img += 1
            next_img <= length(grids) || error("prompt has more images than provided")
            (width, height) = grids[next_img]
            (width > 0 && height > 0) || error("image grid is empty")
            n = width * height
            push!(out_ids, id); push!(out_pos, [p, p, p, p]); p += 1; i += 1
            i <= length(ids) && ids[i] == image_pad || error("vision_start not followed by image_pad")
            start = length(out_ids) + 1
            p0 = p
            for k in 0:(n - 1)
                push!(out_ids, image_pad)
                push!(out_pos, [p0, p0 + k ÷ width, p0 + (k % width), 0])
            end
            push!(images, ImageSpan(start, width, height))
            p = p0 + max(width, height)
            i += 1
            if i <= length(ids) && ids[i] == vision_end
                push!(out_ids, vision_end); push!(out_pos, [p, p, p, p]); p += 1; i += 1
            end
        else
            push!(out_ids, id); push!(out_pos, [p, p, p, p]); p += 1; i += 1
        end
    end
    next_img == length(grids) || error("$(length(grids)-next_img) image grid(s) unused")
    return Prompt(out_ids, out_pos, images, p)
end

function expand_image(ids::Vector{Int}, vs::Int, ve::Int, pad::Int, width::Int, height::Int)
    expand_images(ids, vs, ve, pad, [(width, height)])
end

# Feed a Prompt through the CPU model (image embeddings replace image_pad tokens).
function feed_prompt_cpu!(m::Model, st::State, pr::Prompt, embs::Vector{Vector{Vector{Float32}}})
    length(embs) == length(pr.images) || error("prompt image/embedding count mismatch")
    for (span, e) in zip(pr.images, embs)
        length(e) == n_tokens(span) || error("image at $(span.start): $(length(e)) embeddings, expected $(n_tokens(span))")
    end
    img = 1; row = 0; logits = Float32[]
    for (i, id) in enumerate(pr.ids)
        if img <= length(pr.images) && i >= pr.images[img].start && i < pr.images[img].start + n_tokens(pr.images[img])
            x = embs[img][row + 1]
            row += 1
            if row == n_tokens(pr.images[img])
                img += 1; row = 0
            end
        else
            x = embed(m, id)
        end
        logits = step_embed_h(m, st, x, pr.positions[i], id)[1]
    end
    st.rope_pos = [pr.next_position, pr.next_position, pr.next_position, pr.next_position]
    return logits
end

function feed_prompt_gpu!(gm::GPUModel, st::GPUState, pr::Prompt, embs::Vector{Vector{Vector{Float32}}})
    length(embs) == length(pr.images) || error("prompt image/embedding count mismatch")
    for (span, e) in zip(pr.images, embs)
        length(e) == n_tokens(span) || error("image at $(span.start) mismatch")
    end
    if isempty(pr.images)
        # Pure text: use the batched chunk prefill (experts shared across tokens,
        # token-major dense GEMMs), instead of feeding one token at a time.
        return gpu_prefill!(gm, st, pr.ids)
    end
    img = 1; row = 0; logits = Float32[]
    for (i, id) in enumerate(pr.ids)
        if img <= length(pr.images) && i >= pr.images[img].start && i < pr.images[img].start + n_tokens(pr.images[img])
            x = embs[img][row + 1]
            row += 1
            if row == n_tokens(pr.images[img])
                img += 1; row = 0
            end
        else
            x = embed(gm.m, id)
        end
        logits = gpu_step_embed_h!(gm, st, x, pr.positions[i], id; prefill=true)[1]
    end
    st.rope_pos = [pr.next_position, pr.next_position, pr.next_position, pr.next_position]
    return logits
end

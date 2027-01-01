# GGUF v2/v3 memory-mapped reader with split-shard and PLE-table support.
# Matches reference/RustingStrata/src/gguf.rs behavior needed by Qwen4.

using Mmap

struct TensorInfo
    name::String
    dims::Vector{UInt64}
    ty::UInt32
    offset::UInt64
    file::Int
end

struct GGUF
    meta::Dict{String,Any}
    tensors::Dict{String,TensorInfo}
    files::Vector{Vector{UInt8}}       # mmapped shards
    filepaths::Vector{String}
    data_offsets::Vector{Int}          # 0-based byte offset of data section in each shard
    owned::Vector{Any}                 # keep mmaps alive
end

const PLE_TENSOR = "per_layer_token_embd.weight"

mutable struct GgufReader
    bytes::Vector{UInt8}
    p::Int # 1-based cursor
end

gleft(r::GgufReader) = length(r.bytes) - r.p + 1

function gtake(r::GgufReader, n::Integer)
    n >= 0 || error("negative read")
    r.p + n - 1 <= length(r.bytes) || error("GGUF truncated")
    a = r.p
    r.p += Int(n)
    return a
end

function g_u8(r::GgufReader); i = gtake(r, 1); @inbounds r.bytes[i] end
function g_i8(r::GgufReader); reinterpret(Int8, g_u8(r)) end
function g_u16(r::GgufReader)
    i = gtake(r, 2)
    UInt16(r.bytes[i]) | (UInt16(r.bytes[i+1]) << 8)
end
function g_i16(r::GgufReader); reinterpret(Int16, g_u16(r)) end
function g_u32(r::GgufReader)
    i = gtake(r, 4)
    UInt32(r.bytes[i]) | (UInt32(r.bytes[i+1]) << 8) | (UInt32(r.bytes[i+2]) << 16) | (UInt32(r.bytes[i+3]) << 24)
end
function g_i32(r::GgufReader); reinterpret(Int32, g_u32(r)) end
function g_u64(r::GgufReader)
    lo = UInt64(g_u32(r)); hi = UInt64(g_u32(r)); lo | (hi << 32)
end
function g_i64(r::GgufReader); reinterpret(Int64, g_u64(r)) end
function g_f32(r::GgufReader); reinterpret(Float32, g_u32(r)) end
function g_f64(r::GgufReader); reinterpret(Float64, g_u64(r)) end
function g_bool(r::GgufReader); g_u8(r) != 0 end
function g_str(r::GgufReader)
    n = g_u64(r)
    n <= UInt64(gleft(r)) || error("GGUF string length exceeds remaining data")
    i = gtake(r, Int(n))
    String(copy(@view r.bytes[i:i+Int(n)-1]))
end

function g_val(r::GgufReader, t::Integer)
    t == 0 && return g_u8(r)
    t == 1 && return g_i8(r)
    t == 2 && return g_u16(r)
    t == 3 && return g_i16(r)
    t == 4 && return g_u32(r)
    t == 5 && return g_i32(r)
    t == 6 && return g_f32(r)
    t == 7 && return g_bool(r)
    t == 8 && return g_str(r)
    t == 10 && return g_u64(r)
    t == 11 && return g_i64(r)
    t == 12 && return g_f64(r)
    if t == 9
        et = g_u32(r)
        n = g_u64(r)
        n <= UInt64(gleft(r)) || error("GGUF array length exceeds remaining data")
        n > 10_000_000 && error("GGUF array too large")
        vals = Vector{Any}(undef, Int(n))
        for i in 1:Int(n)
            vals[i] = g_val(r, et)
        end
        return vals
    end
    error("unknown GGUF value type $t")
end

as_u64(v::Bool) = UInt64(v)
as_u64(v::Integer) = v isa Signed && v < 0 ? nothing : UInt64(v)
as_u64(v) = nothing

as_i64(v::Integer) = Int64(v)
as_i64(v::Bool) = Int64(v)
as_i64(v) = nothing

as_f32(v::Integer) = Float32(v)
as_f32(v::AbstractFloat) = Float32(v)
as_f32(v::Bool) = Float32(v)
as_f32(v) = nothing

as_f64(v::Integer) = Float64(v)
as_f64(v::AbstractFloat) = Float64(v)
as_f64(v::Bool) = Float64(v)
as_f64(v) = nothing

as_str(v) = v isa String ? v : nothing
as_arr(v) = v isa AbstractVector ? v : nothing
as_bool(v::Bool) = v
as_bool(v::Integer) = v != 0
as_bool(v) = nothing

function parse_shard(path::String, fileidx::Int)
    isfile(path) || error("open $path: no such file")
    io = open(path, "r")
    raw = try
        Mmap.mmap(io, Vector{UInt8})
    finally
        close(io)
    end
    isempty(raw) && error("$path: empty file")
    r = GgufReader(raw, 1)
    gtake(r, 4)
    String(raw[1:4]) == "GGUF" || error("$path: not a GGUF file")
    ver = g_u32(r)
    (2 <= ver <= 3) || error("unsupported GGUF version $ver")
    nt = g_u64(r); nkv = g_u64(r)
    (nt > 10_000_000 || nkv > 10_000_000) && error("$path: unreasonable GGUF counts")
    meta = Dict{String,Any}()
    for _ in 1:Int(nkv)
        k = g_str(r)
        t = g_u32(r)
        meta[k] = g_val(r, t)
    end
    tensors = Dict{String,TensorInfo}()
    for _ in 1:Int(nt)
        name = g_str(r)
        nd = g_u32(r)
        nd > 64 && error("$path: tensor rank too large")
        dims = UInt64[g_u64(r) for _ in 1:nd]
        ty = g_u32(r)
        offset = g_u64(r)
        tensors[name] = TensorInfo(name, dims, ty, offset, fileidx)
    end
    alignv = get(meta, "general.alignment", UInt64(32))
    align = as_u64(alignv)
    align === nothing && error("$path: bad general.alignment")
    align == 0 && error("$path: general.alignment is zero")
    align > 1 << 20 && error("$path: general.alignment too large")
    data_offset = (((r.p - 1) + align - 1) ÷ align) * align
    data_offset <= length(raw) || error("$path: GGUF truncated (no data section)")
    # Validate known tensor extents.
    for t in values(tensors)
        isempty(t.dims) && continue
        tyv = try ggmltype(t.ty) catch; nothing end
        tyv === nothing && continue
        rb = row_bytes(tyv, t.dims[1])
        total = UInt128(rb)
        for d in t.dims[2:end]
            total *= UInt128(d)
        end
        (UInt128(t.offset) + total) <= UInt128(length(raw) - data_offset) ||
            error("$path: GGUF truncated (tensor $(t.name) lies past the end of the file; re-download it)")
    end
    return (meta, tensors, raw, data_offset)
end

function is_ple_only(tensors::Dict{String,TensorInfo})
    !isempty(tensors) && all(k -> k == PLE_TENSOR, keys(tensors))
end

function split_sibling(path::String, i::Int, n::Int)
    d = dirname(path)
    base = basename(path)
    tag = "-00001-of-$(lpad(n, 5, '0')).gguf"
    endswith(base, tag) || error("$path: split model; open its first shard (*$tag)")
    stem = base[1:end-length(tag)]
    joinpath(d, "$(stem)-$(lpad(i, 5, '0'))-of-$(lpad(n, 5, '0')).gguf")
end

function add_ple_file!(meta, tensors, files, filepaths, data_offsets, owned, path, arch, plepath)
    haskey(tensors, PLE_TENSOR) && return
    ple_meta = get(meta, "$(arch).ple.heads_per_ngram", nothing) !== nothing ||
               as_u64(get(meta, "$(arch).embedding_length_per_layer_input", UInt64(0))) != 0
    ple_meta || return
    file = plepath
    if file === nothing
        dir = dirname(abspath(path))
        found = String[]
        for f in readdir(dir; join = true)
            f == path && continue
            endswith(lowercase(f), ".gguf") || continue
            occursin("ple", lowercase(basename(f))) || continue
            try
                m, t, _, _ = parse_shard(f, 0)
                haskey(t, PLE_TENSOR) && push!(found, f)
            catch
            end
        end
        sort!(found)
        isempty(found) && error("$path: this file has no n-gram table ($PLE_TENSOR); put its GGUF (a name with PLE in it) next to the model or pass it with `ple=`")
        file = first(found)
    end
    file = abspath(file)
    m, t, raw, doff = parse_shard(file, length(files))
    tinfo = get(t, PLE_TENSOR, nothing)
    tinfo === nothing && error("$file: no tensor $PLE_TENSOR")
    # Map only the table tensor from this file.
    push!(files, raw)
    push!(filepaths, file)
    push!(data_offsets, doff)
    tensors[PLE_TENSOR] = TensorInfo(tinfo.name, tinfo.dims, tinfo.ty, tinfo.offset, length(files) - 1)
    return
end

function open_gguf(path::String; ple::Union{Nothing,String}=nothing)
    path = abspath(path)
    meta, tensors, raw, doff = parse_shard(path, 0)
    files = Vector{Vector{UInt8}}([raw])
    filepaths = String[path]
    data_offsets = Int[doff]
    owned = Any[]
    n = Int(as_u64(get(meta, "split.count", UInt64(1)))::UInt64)
    ple_left = ple
    if n > 1
        for i in 2:n
            p = split_sibling(path, i, n)
            take_ple = false
            if !isfile(p)
                ple_left === nothing && error("shard $i of $n: $p missing (pass a shard that is in another folder with `ple=`)")
                p = ple_left; ple_left = nothing; take_ple = true
            elseif ple_left !== nothing
                try
                    _, st, _, _ = parse_shard(p, 0)
                    if is_ple_only(st)
                        p = ple_left; ple_left = nothing; take_ple = true
                    end
                catch
                end
            end
            sm, st, sraw, sdoff = parse_shard(p, length(files))
            no = get(sm, "split.no", nothing)
            if take_ple && (no === nothing || Int(as_u64(no)) + 1 != i) && haskey(st, PLE_TENSOR)
                push!(files, sraw); push!(filepaths, p); push!(data_offsets, sdoff)
                tensors[PLE_TENSOR] = TensorInfo(PLE_TENSOR, st[PLE_TENSOR].dims, st[PLE_TENSOR].ty, st[PLE_TENSOR].offset, length(files) - 1)
                continue
            end
            if no !== nothing && Int(as_u64(no)::UInt64) + 1 != i
                error("$p: not shard $i of $n")
            end
            push!(files, sraw); push!(filepaths, p); push!(data_offsets, sdoff)
            for (k, t) in st
                haskey(tensors, k) && error("tensor $k in two shards")
                tensors[k] = TensorInfo(t.name, t.dims, t.ty, t.offset, length(files) - 1)
            end
        end
    end
    arch = as_str(get(meta, "general.architecture", ""))
    arch === nothing && (arch = "")
    if !haskey(tensors, PLE_TENSOR)
        add_ple_file!(meta, tensors, files, filepaths, data_offsets, owned, path, arch, ple_left)
    end
    return GGUF(meta, tensors, files, filepaths, data_offsets, owned)
end

# --- metadata helpers ---
gget(g::GGUF, key::String) = get(g.meta, key, nothing)
function greq(g::GGUF, key::String)
    haskey(g.meta, key) || error("missing GGUF key $key")
    g.meta[key]
end

function abs_offset(g::GGUF, t::TensorInfo)
    g.data_offsets[t.file + 1] + Int(t.offset)
end

function raw_bytes(g::GGUF, t::TensorInfo)
    ty = ggmltype(Int(t.ty))
    n = row_bytes(ty, t.dims[1]) * (length(t.dims) > 1 ? prod(t.dims[2:end]) : UInt64(1))
    n = Int(n)
    base = g.files[t.file + 1]
    off = abs_offset(g, t)
    off + n <= length(base) || error("tensor $(t.name) lies past end of file")
    unsafe_wrap(Array, Ptr{UInt8}(pointer(base) + off), n; own = false)
end

function tensor_row_bytes(g::GGUF, t::TensorInfo)
    ty = ggmltype(Int(t.ty))
    row_bytes(ty, t.dims[1])
end

# Raw mmap access without slicing/copying.
raw_ptr(g::GGUF, t::TensorInfo) = Ptr{UInt8}(pointer(g.files[t.file + 1]) + abs_offset(g, t))
raw_ptr(g::GGUF, fileidx::Int, byteoff::Int) = Ptr{UInt8}(pointer(g.files[fileidx + 1]) + byteoff)

function read_tensor_f32!(g::GGUF, t::TensorInfo, row::Integer, out::AbstractVector{Float32})
    ty = ggmltype(Int(t.ty))
    cols = Int(t.dims[1])
    rb = row_bytes(ty, cols)
    ptr = raw_ptr(g, t) + (row - 1) * rb
    src = unsafe_wrap(Array, ptr, rb; own = false)
    dequant_row!(ty, src, out)
    return out
end

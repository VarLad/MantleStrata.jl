# Backend interface. GPU-specific functionality lives in package extensions
# (ext/InferStrataCUDAExt.jl for CUDA); core code only calls this interface.

abstract type AbstractBackend end

function backend_ops end
function backend_functional end
function backend_device end
function backend_synchronize end
function backend_free_memory end

# Device intrinsics used by backend-agnostic kernels. Structurally-specialized
# methods for a backend are supplied by its extension; the generic versions
# below are portable fallbacks.
@inline function _signed_byte(x::UInt32, sh::Int)
    Int(reinterpret(Int8, UInt8((x >> sh) & 0xff)))
end

@inline function device_dp4a(::Val{B}, a::Int32, b::Int32, c::Int32) where B
    au = reinterpret(UInt32, a)
    bu = reinterpret(UInt32, b)
    s = Int(c)
    for j in 0:3
        sh = 8 * j
        s += _signed_byte(au, sh) * _signed_byte(bu, sh)
    end
    return reinterpret(Int32, UInt32(s))
end

@inline function device_load_u32(::Val{B}, addr::UInt64) where B
    return unsafe_load(Ptr{UInt32}(UInt(addr)))
end

@inline function device_shfl_down(::Val{B}, val::Float32, delta::Int) where B
    return val
end

const BACKEND_DEVICES = IdDict{Any,Any}()
backend_register_device!(dev, ops) = (BACKEND_DEVICES[dev] = ops)
backend_synchronize_device(dev) = Base.invokelatest(backend_synchronize, BACKEND_DEVICES[dev])

# Return the backend implementation supplied by the loaded backend extension.
function backend_for(sym::Symbol)
    return Base.invokelatest(backend_ops, Val(sym))
end

function backend_matmul_f16! end
function backend_graph_available end
function backend_graph_run! end
function backend_graph_clear! end
function backend_pinned_vector end
function backend_async_copy_to_device! end
function backend_async_copy_from_device! end

# Launch a kernel either eagerly or as a Mantle graph dispatch when recording.
@inline function gpu_launch!(dev, wg, kernel, args...; ndrange)
    g = get(task_local_storage(), :ist_graph, nothing)
    if g === nothing
        return kernel(dev, wg)(args...; ndrange=ndrange)
    end
    Mantle.dispatch!(g, kernel, args, ndrange; group=wg)
    return nothing
end

function backend_unsupported(ops)
    error("GPU backend $(typeof(ops)) is not implemented")
end

backend_matmul_f16!(ops, C, A, B, M::Int, N::Int, K::Int) = nothing
backend_graph_available(ops) = false
backend_graph_clear!(ops) = nothing
backend_functional(ops::AbstractBackend) = backend_unsupported(ops)
backend_device(ops::AbstractBackend) = backend_unsupported(ops)
backend_synchronize(ops::AbstractBackend) = backend_unsupported(ops)
backend_free_memory(ops::AbstractBackend) = backend_unsupported(ops)

# Optional host-visible unified buffers + direct host pointer (for GPU->host mailboxes).
backend_unified_array(ops, ::Type{T}, n::Int) where T = nothing
backend_unified_ptr(ops, a) = nothing

module InferStrataCUDAExt

import InferStrata
import CUDA
import Mantle

struct CUDABackend <: InferStrata.AbstractBackend end

InferStrata.backend_ops(::Val{:cuda}) = CUDABackend()
InferStrata.backend_functional(::CUDABackend) = CUDA.functional()
InferStrata.backend_device(::CUDABackend) = Mantle.Device(Mantle.CUDAAPI())
InferStrata.backend_synchronize(::CUDABackend) = CUDA.synchronize()
InferStrata.backend_free_memory(::CUDABackend) = Int(CUDA.free_memory())

InferStrata.backend_pinned_vector(::CUDABackend, ::Type{Float32}, n::Int) =
    CUDA.pin(Array{Float32}(undef, n))
InferStrata.backend_async_copy_to_device!(::CUDABackend, dst, src, n::Int) =
    copyto!(dst, 1, src, 1, n)
InferStrata.backend_async_copy_from_device!(::CUDABackend, dst, src, n::Int) =
    copyto!(dst, 1, src, 1, n)

@inline InferStrata.device_shfl_down(::Val{:cuda}, val::Float32, delta::Int) =
    CUDA.shfl_down_sync(typemax(UInt32), val, delta)

# CUDA dp4a for the warp-per-row quantized GEMV kernel.
@inline InferStrata.device_dp4a(::Val{:cuda}, a::Int32, b::Int32, c::Int32) =
    CUDA.dp4a(a, b, c)

# Unaligned read-only global load used by packed 16/32-bit quant readers.
@inline function ldu32_addr(addr::UInt64)
    Base.llvmcall("""%v = call i32 asm "ld.global.nc.u32 \$0, [\$1];", "=r,l"(i64 %0)
        ret i32 %v""", UInt32, Tuple{UInt64}, addr)
end

@inline InferStrata.device_load_u32(::Val{:cuda}, addr::UInt64) = ldu32_addr(addr)

@inline InferStrata.b8(src::CUDA.CuDeviceArray, o::Int) = Int(src[o + 1])

@inline function InferStrata.b32(src::CUDA.CuDeviceArray, o::Int)
    addr = UInt64(UInt(pointer(src))) + UInt64(o)
    a = addr & ~UInt64(3)
    sh = Int(addr & 3) * 8
    w0 = ldu32_addr(a)
    return sh == 0 ? w0 : ((w0 >> sh) | (ldu32_addr(a + 4) << (32 - sh)))
end

@inline function InferStrata.b16(src::CUDA.CuDeviceArray, o::Int)
    addr = UInt64(UInt(pointer(src))) + UInt64(o)
    a = addr & ~UInt64(3)
    sh = Int(addr & 3) * 8
    w0 = ldu32_addr(a)
    return UInt16(sh == 0 ? (w0 & 0xffff) : ((w0 >> sh) & 0xffff))
end

end

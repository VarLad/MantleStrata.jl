module InferStrataVulkanExt

import InferStrata
import Mantle

struct VulkanBackend <: InferStrata.AbstractBackend end

InferStrata.backend_ops(::Val{:vulkan}) = VulkanBackend()

function InferStrata.backend_functional(::VulkanBackend)
    try
        return !isempty(Mantle.devices(Mantle.VulkanAPI()))
    catch
        return false
    end
end

InferStrata.backend_device(::VulkanBackend) = Mantle.Device(Mantle.VulkanAPI())

function InferStrata.backend_synchronize(::VulkanBackend)
    Mantle.waitidle(Mantle.Device(Mantle.VulkanAPI()))
    return
end

function InferStrata.backend_free_memory(::VulkanBackend)
    dev = Mantle.Device(Mantle.VulkanAPI())
    cap = Int(Mantle.capacity(dev))
    u = Mantle.gpu_memory_usage(dev)
    # gpu_live_bytes already includes reserved pool memory.
    return max(0, cap - Int(u.live_bytes))
end

# Host-pinned staging is a no-op on Vulkan; Mantle copies through its upload queue.
InferStrata.backend_pinned_vector(::VulkanBackend, ::Type{T}, n::Int) where T =
    Vector{T}(undef, n)
InferStrata.backend_async_copy_to_device!(::VulkanBackend, dst, src, n::Int) =
    (copyto!(dst, 1, src, 1, n); nothing)
InferStrata.backend_async_copy_from_device!(::VulkanBackend, dst, src, n::Int) =
    (copyto!(dst, 1, src, 1, n); nothing)

function InferStrata.backend_unified_array(::VulkanBackend, ::Type{T}, n::Int) where T
    dev = Mantle.Device(Mantle.VulkanAPI())
    return Mantle.devicearray(dev, T, (n,); unified = true)
end

function InferStrata.backend_unified_ptr(::VulkanBackend, a)
    mb = a.buf[]
    return Ptr{eltype(a)}(mb.mapped_ptr + a.offset)
end

# SPIR-V / Lava device intrinsics.
@inline InferStrata.device_dp4a(::Val{:vulkan}, a::Int32, b::Int32, c::Int32) =
    Mantle.Shaders.dot4x8(reinterpret(UInt32, a), reinterpret(UInt32, b)) + c
@inline InferStrata.device_shfl_down(::Val{:vulkan}, val::Float32, delta::Int) =
    Mantle.Lava.subgroup_shuffle_down(val, delta)

const VK_GRAPH_PLANS = Dict{Any,Any}()

InferStrata.backend_graph_available(::VulkanBackend) =
    get(ENV, "STRATA_NO_GRAPH", "0") != "1"

function InferStrata.backend_graph_run!(::VulkanBackend, key, builder)
    ent = get(VK_GRAPH_PLANS, key, nothing)
    if ent === nothing
        dev = Mantle.Device(Mantle.VulkanAPI())
        g = Mantle.Graph(dev)
        old = get(task_local_storage(), :ist_graph, nothing)
        task_local_storage(:ist_graph, g)
        state = try
            builder(g)
        finally
            task_local_storage(:ist_graph, old)
        end
        pl = Mantle.record!(Mantle.Plan(g))
        ent = (pl, state)
        VK_GRAPH_PLANS[key] = ent
    end
    pl, state = ent
    Mantle.run!(pl)
    return state
end

function InferStrata.backend_graph_clear!(::VulkanBackend)
    for (pl, _) in values(VK_GRAPH_PLANS)
        try
            Mantle.free!(pl)
        catch
        end
    end
    empty!(VK_GRAPH_PLANS)
    return
end

# Cooperative-matrix GEMM for the Vulkan path: C(M×N) = A(M×K row-major) * B(K×N col-major).
function vk_coopmat_gemm!(C, A, B, MM::Int32, NN::Int32, KK::Int32)
    gx = Int(Mantle.Lava.KI.get_group_id().x) - 1
    gy = Int(Mantle.Lava.KI.get_group_id().y) - 1
    acc = Mantle.Shaders.coopmat_zero(Mantle.AcceleratedMatrix{Float32,16,16,Mantle.Accumulator})
    k = Int32(0)
    while k < KK
        a = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.MatrixA}(
            pointer(A), gx * 16 * Int(KK) + Int(k) + 1, Int(KK), Val(true))
        b = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.MatrixB}(
            pointer(B), Int(k) + gy * 16 * Int(KK) + 1, Int(KK))
        acc = Mantle.coopmat_muladd(a, b, acc)
        k += Int32(16)
    end
    Mantle.Shaders.coopmat_store(pointer(C), gx * 16 + gy * 16 * Int(MM) + 1, Int(MM), acc)
    return
end

function InferStrata.backend_matmul_f16!(::VulkanBackend, C, A, B, M::Int, N::Int, K::Int)
    (M % 16 == 0 && N % 16 == 0 && K % 16 == 0) || return nothing
    dev = Mantle.Device(Mantle.VulkanAPI())
    Mantle.Lava.KI.@launch dev numgroups = (M ÷ 16, N ÷ 16, 1) workgroupsize = 32 vk_coopmat_gemm!(
        C, A, B, Int32(M), Int32(N), Int32(K))
    return true
end

# Unaligned packed reads from Vulkan storage buffers (BDA pointers).
@inline InferStrata.b8(src::Mantle.Lava.PointerArray, o::Int) =
    Int(unsafe_load(Ptr{UInt8}(pointer(src) + o)))
@inline InferStrata.b16(src::Mantle.Lava.PointerArray, o::Int) =
    UInt16(unsafe_load(Ptr{UInt16}(pointer(src) + o)))
@inline InferStrata.b32(src::Mantle.Lava.PointerArray, o::Int) =
    unsafe_load(Ptr{UInt32}(pointer(src) + o))
@inline InferStrata.packed4_i8(src::Mantle.Lava.PointerArray, o::Int) =
    reinterpret(Int32, unsafe_load(Ptr{UInt32}(pointer(src) + o)))

end

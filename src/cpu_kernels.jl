# KernelAbstractions CPU-backend linear algebra kernels (shared quantized dequant
# and f32 matvec kernels with the CUDA path).

const KA_CPU = KernelAbstractions.CPU()
const CPU_LUT_TABLES = (
    collect(IQ1S_GRID), collect(IQ2XS_GRID), collect(IQ2XXS_GRID), collect(IQ2S_GRID),
    collect(IQ3XXS_GRID), collect(IQ3S_GRID), collect(KSIGNS_IQ2XS),
    collect(KVALUES_IQ4NL), vec(TQ_LUT))

function cpu_tensor_meta(t::Tensor)
    ty = t.ty
    if ty in (F32, F16, BF16, F8E4M3)
        t.cols % 32 == 0 || error("CPU KA dequant: cols $(t.cols) not divisible by 32 for $ty")
        return (32, block_bytes(ty) * 32, t.cols ÷ 32)
    end
    be = block_elems(ty); bb = block_bytes(ty)
    t.cols % be == 0 || error("CPU KA dequant: cols $(t.cols) not divisible by $be for $ty")
    return (be, bb, t.cols ÷ be)
end

function cpu_matvec(t::Tensor, x::AbstractVector{Float32})
    cols = t.cols; rows = t.rows
    length(x) == cols || error("cpu_matvec dimension: $(cols) cols, input $(length(x))")
    xv = x isa Vector{Float32} ? x : Vector{Float32}(x)
    out = Vector{Float32}(undef, rows)
    if t.ty == F32 && t.scale == 1.0f0
        w = unsafe_wrap(Array, Ptr{Float32}(tensor_ptr(t)), rows * cols; own=false)
        f32_matvec_kernel!(KA_CPU, 256)(out, w, xv, cols, rows, 0; ndrange = rows)
        return out
    end
    be, bb, bpr = cpu_tensor_meta(t)
    nb = tensor_nbytes(t)
    nb == 0 && return fill!(out, 0.0f0)
    src = unsafe_wrap(Array, tensor_ptr(t), nb; own=false)
    chunk = rows
    scratch = Vector{Float32}(undef, chunk * cols)
    start = 0
    while start < rows
        rc = min(chunk, rows - start)
        dequant_rows_kernel!(KA_CPU, 256)(scratch, src, 0, start, rc, cols,
            Val(Int(t.ty)), be, bb, bpr, t.scale, CPU_LUT_TABLES...;
            ndrange = (bpr, rc))
        f32_matvec_kernel!(KA_CPU, 256)(out, scratch, xv, cols, rc, start; ndrange = rc)
        start += rc
    end
    return out
end

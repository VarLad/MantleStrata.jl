# Compare the two Julia projection strategies on RustingStrata test data.
# Run on AArch64 with julia --project --startup-file=no -t1 benchmark/projections.jl
# See PERFORMANCE.md for the pinned fixture revision and setup instructions.
using InferStrata
using Random

const IS = InferStrata
const FIXDIR = get(ENV, "RUSTINGSTRATA_FIXTURES",
                   joinpath(@__DIR__, "..", "reference", "RustingStrata", "tests", "fixtures"))

# The staged baseline specializes on the same format as the fused kernel.
# Using a runtime integer here would also measure format dispatch overhead.
function staged!(out, row, src, x, bb, blocks, format::Val)
    for r in 0:length(out)-1
        for b in 0:blocks-1
            IS.gpu_dequant_block!(row, b*256, format, src, (r*blocks+b)*bb,
                                  1f0, IS.CPU_LUT_TABLES...)
        end
        out[r+1] = IS.decode_dot(row, 0, x, length(x))
    end
end

function fused!(out, row, src, x, bb, blocks, format::Val)
    IS.decode_partition!(out, row, src, 0, x, 1f0, 256, bb, blocks, format, 1, 1)
end

function measure(name, ty, format::Val)
    raw = read(joinpath(FIXDIR, name * ".raw"))
    rust = copy(reinterpret(Float32, read(joinpath(FIXDIR, name * ".f32"))))
    bb = IS.block_bytes(ty)
    blocks = length(raw) ÷ bb
    @assert blocks > 0 && length(raw) == blocks*bb && length(rust) == blocks*256

    # Repeat whole rows to amortize timer overhead. This is a cache-resident
    # CPU kernel measurement, not a model throughput or Rust timing result.
    rows = 512
    src = repeat(raw, rows)
    x = randn(MersenneTwister(63), Float32, length(rust))
    row = similar(x)
    out = zeros(Float32, rows)
    # Rust supplies decoded weights. Both projections use Julia's own
    # reduction tree, which isolates errors in unpacking or accumulation.
    want = IS.decode_dot(rust, 0, x, length(x))
    times = zeros(11, 2)
    for round in 1:13
        for variant in (isodd(round) ? (1:2) : (2:-1:1))
            fill!(out, NaN32)
            sample = @timed if variant == 1
                staged!(out, row, src, x, bb, blocks, format)
            else
                fused!(out, row, src, x, bb, blocks, format)
            end
            @assert all(isequal(want), out) (name, variant, want, first(out))
            if round > 2
                @assert sample.bytes == 0 (name, variant, sample.bytes)
                times[round-2, variant] = sample.time
            end
        end
    end
    staged, fused = sort(times; dims=1)[6, :]
    println((; name, rows, columns=length(x), staged, fused, speedup=staged/fused))
end

Sys.ARCH === :aarch64 || error("Fused projection kernels require AArch64")
for (name, ty) in (("Q4_K", IS.Q4K), ("Q5_K", IS.Q5K), ("Q6_K", IS.Q6K))
    measure(name, ty, Val(Int(ty)))
end

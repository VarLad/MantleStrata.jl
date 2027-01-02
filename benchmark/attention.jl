# Run from the package root with julia --project -t8 benchmark/attention.jl
# No model download is needed. The input is deterministic and generated
# before timing. Use an otherwise idle machine for thread scaling results.
using InferStrata
using Random
const IS = InferStrata

# Reference implementation from the per-query decoder. Keeping the same
# cache format and softmax isolates the benefit of sharing decoded rows.
function per_query!(out, scores, q, kc, vc, cells, hd, nh, nkv, scale)
    sc = view(scores, 1:length(cells))
    for h in 0:nh-1
        g = h ÷ (nh ÷ nkv)
        qh = view(q, h*hd+1:(h+1)*hd)
        oh = view(out, h*hd+1:(h+1)*hd)
        for (i,t) in enumerate(cells)
            sc[i] = IS.kdot(kc, (t*nkv+g)*hd, qh) * scale
        end
        IS.softmax!(sc)
        for (i,t) in enumerate(cells)
            IS.kaxpy!(vc, (t*nkv+g)*hd, sc[i], oh)
        end
    end
    return out
end

function measure(mode, n; hd=128, nh=32, nkv=8)
    rng = MersenneTwister(63)
    kc = IS.KvBuf(mode; hd, nkv)
    vc = IS.KvBuf(mode; hd, nkv)
    for pos in 0:n-1, cache in (kc, vc)
        IS.kwrite_row!(cache, pos, randn(rng, Float32, hd*nkv), 0)
    end
    q = randn(rng, Float32, hd*nh)
    out, ref = similar(q), similar(q)
    scores = zeros(Float32, n*nh + nkv*hd)
    cells = 0:n-1
    scale = 1f0 / sqrt(Float32(hd))
    times = zeros(11, 3)
    # Reverse the order on alternate rounds. Discard two complete warm-up
    # rounds and check every result before computing any speedup.
    for round in 1:13
        for variant in (isodd(round) ? (1:3) : (3:-1:1))
            fill!(out, 0f0)
            sample = @timed if variant == 1
                per_query!(out, scores, q, kc, vc, cells, hd, nh, nkv, scale)
            else
                IS.grouped_attention!(out, scores, q, kc, vc, cells, 0,
                                      hd, nh, nkv, scale, variant == 3)
            end
            round == 1 && variant == 1 && copyto!(ref, out)
            @assert isequal(out, ref)
            if round > 2
                @assert sample.bytes == 0 (mode, n, variant, sample.bytes)
                times[round-2, variant] = sample.time
            end
        end
    end
    base, serial, parallel = sort(times; dims=1)[6, :]
    println((; mode, n, base, serial, parallel, reuse=base/serial, combined=base/parallel))
end

println("Julia ", VERSION, ", threads ", Threads.nthreads())
for mode in (:q4, :q5, :q2), n in (128, 512, 2048)
    measure(mode, n)
end

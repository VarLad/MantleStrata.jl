# MantleStrata CPU inference performance

Measurements use Julia 1.13.6 on Apple M2 Max and Intel Core i7-12700 (Zorin). The implementation lives on the Mac branch `perf/workspaces`. The Zorin runs use the same isolated kernel source in memory.

## Direct comparison with the original repository

The PR decoded **2.35–5.02× as many tokens per second** as [the original VarLad implementation](https://github.com/VarLad/MantleStrata.jl/commit/cae48d86c8fd0f9d637b4823ac9408dd97ffda8d) on the random-weight micro-Qwen4 MoE Q4_K_M model. All 24 paired comparisons favored the PR. These are CPU measurements of token decoding and sampling, excluding model loading, prompt processing and text rendering.

Each cell shows **original → PR** median milliseconds per token. A and B are separate campaigns on the M2 Max. Each reversed the order in which the implementations processed each token. Ratios compare medians from the same pass.

| KV cache | A, original first | A, PR first | B, original first | B, PR first | Throughput ratio |
|---|---:|---:|---:|---:|---:|
| F16 | 65.72 → 22.80 | 62.34 → 19.77 | 62.02 → 16.19 | 62.65 → 17.21 | 2.88–3.83× |
| Q8 | 76.39 → 17.81 | 74.74 → 15.51 | 76.82 → 17.51 | 76.98 → 17.89 | 4.29–4.82× |
| Q4 | 82.60 → 22.15 | 95.26 → 37.29 | 76.23 → 17.29 | 76.48 → 16.63 | 2.55–4.60× |
| Q5 | 83.14 → 17.95 | 107.58 → 45.73 | 82.91 → 17.35 | 81.32 → 16.20 | 2.35–5.02× |
| Q2 | 79.95 → 18.54 | 94.37 → 34.43 | 81.34 → 17.52 | 79.38 → 16.65 | 2.74–4.77× |
| F32 | 63.84 → 20.89 | 61.12 → 17.02 | 61.57 → 16.66 | 63.20 → 17.48 | 3.06–3.70× |

### Method and limits

- Julia 1.13.6, eight threads, same checksum-verified GGUF and matched sampler settings (temperature 0.8, top-k 40, top-p 0.95, seed 1). Both implementations started at token 1 with fresh states. Each pass decoded 128 tokens and excluded the first 16 from timing.
- The driver loaded the original source from Git into a separate Julia module in the same process, redirecting includes and dependency imports. The original engine path used `step!(model, state, token)`. The PR used `decode_token!` with a state-owned workspace. Each used its own `pick!`. Both samplers reserved history before timing. The public PR method returning an owned copy was not timed.
- All 3,072 paired steps matched exactly for logits, sampled tokens, position counters, PLE history, recurrent state, attention indices and KV buffers. Original median Julia allocation volume was 559.8–560.9 MB per token. The PR recorded zero bytes in every measured step after warm-up. Allocation volume counts repeated temporary storage, not peak memory usage.
- The background load monitor failed during A. During B, 43 samples at five-second intervals detected no concurrent Julia process. Other processes averaged 242% CPU and peaked at 821% on a scale of 100% per core. The machine was shared. The table retains both campaigns to show timing variability.

### Projection comparison with the original CPU path

Both versions received identical 512-row matrices constructed from the verified RustingStrata fixtures and the same seeded Float32 vector. The original `cpu_matvec` allocated its output and materialized a matrix. The PR's `decode_mv!` reused reserved storage. Each timing is the median of 21 calls after four warm-up calls, alternating execution order. Both implementations matched the reference-weight dot products exactly.

| Weight format | A, one thread, µs original → PR | B, one thread, µs original → PR | One-thread throughput ratio | Eight-thread throughput ratio |
|---|---:|---:|---:|---:|
| Q4_K | 869.21 → 355.17 | 849.33 → 354.54 | 2.40–2.45× | 43.53–47.38× |
| Q5_K | 1114.88 → 741.00 | 1042.25 → 712.54 | 1.46–1.50× | 10.16–11.44× |
| Q6_K | 362.54 → 184.13 | 402.38 → 188.58 | 1.97–2.13× | 24.08–60.07× |

The original eight-thread kernel was slower than its own single-thread version on these small matrices. Its scheduling and allocation overhead makes the eight-thread ratios unusually large. They do not predict model throughput. The PR recorded zero bytes per measured projection, versus 4,196,624 bytes for Q4_K and Q5_K and 1,050,896 bytes for Q6_K in the original.

**Q4_K was 2.40–2.45× faster than the original on one thread.** The 0.775–0.777× ratio reported later compares the fused kernel with a separate optimized staged loop introduced for benchmarking. That loop remains a faster alternative in this isolated case. It was never the original decoder.

## Incremental measurements

The following sections compare intermediate implementations and explain where the gains came from. Their baselines differ from the original repository comparison above.

| Change | Isolated throughput on M2 Max | End-to-end throughput change on M2 Max |
|---|---:|---:|
| Q4_K packed-byte decoding | Not recorded separately | +2% to +14% |
| Fused Q4_K decoding and dot product | 1.09–1.10× | +6% to +31% |
| Fused Q5_K decoding and dot product | 1.64–1.67× | No consistent change for Q5_K and Q6_K together |
| Fused Q6_K decoding and dot product | 1.60–1.63× | Combined range −2.2% to +2.4% |
| Q4 key and value cache | 7.54–7.60× | +70% to +75% |
| Q5 key and value cache | 7.09–7.16× | +85% to +87% |
| Q2 key and value cache | 7.75–7.91× | +81% to +84% |

The new grouped-query path improved end-to-end throughput by a further 6.7–15.4% for Q4, 9.5–19.9% for Q5 and 6.1–14.7% for Q2.

Each row compares against the preceding implementation. The gains cannot be added. End-to-end tests used eight CPU threads and a random-weight micro-Qwen4 MoE Q4_K_M model. Its 145 Q4_K, three Q5_K and 19 Q6_K tensors help explain the small overall impact of the latter two formats. Results on production models may differ.

## Implementation

- Reusable Qwen3 and Qwen4 workspaces reserve decoding, sampling, routing and cache storage. Borrowed outputs must be copied if needed after the next step. Zero-allocation results require warm-up and sufficient reserved capacity.
- Dense and MoE projections split rows across logical workers. Common formats specialize at compile time. Rare formats use an integer identifier to avoid runtime type construction.
- The ARM kernels unpack weights directly into 16 accumulation lanes and preserve the original reduction order. Q4_K with a non-unit scale retains the faster staged implementation.
- Packed attention loads scale metadata once per block. It consumes keys in column order and updates values without allocating a temporary row for each cache entry.

## KV cache measurements

The isolated test scans 128-dimensional keys and values on one thread. Each cell reports speedup over the previous scalar reader.

| Cache | M2 Max at 128 / 512 / 2,048 positions | i7-12700 at 128 / 512 / 2,048 positions |
|---|---|---|
| Q4 | 7.58× / 7.60× / 7.54× | 8.92× / 8.90× / 8.87× |
| Q5 | 7.16× / 7.09× / 7.09× | 6.52× / 6.45× / 6.30× |
| Q2 | 7.91× / 7.79× / 7.75× | 7.76× / 7.80× / 7.75× |

| Cache | Before, ms/token | After, ms/token | Gain in reverse-order pass |
|---|---:|---:|---:|
| Q4 | 28.40 | 16.27 | +70.0% |
| Q5 | 31.36 | 16.74 | +85.5% |
| Q2 | 30.26 | 16.45 | +81.3% |

Latency is the median of warmed steps in the first 128-token Mac run. The second pass reversed measurement order. F16, F32 and Q8 showed no consistent improvement.

## Validation before grouped-query changes

All 24 differential scenarios matched for logits, sampled tokens, hidden state and KV or recurrent state. Warmed decoding allocated zero measured bytes. JET and AllocCheck reported zero issues for the isolated packed projections, key dot product and value accumulation. Full hybrid decoding retained five JET reports and 86 AllocCheck findings including two potential dynamic calls. The pre-GQA comparison used synthetic inputs and the micro-Qwen4 model. RustingStrata fixture validation is reported separately below.

## Memory bandwidth and grouped-query attention

### Streaming bandwidth

The benchmark scales a 256 MiB Float32 array into a second array of the same size. Rates count useful reads and writes in decimal GB/s, using the median of 11 passes after warm-up. These rates describe a CPU streaming workload. They exclude write-allocate traffic and do not establish the hardware limit or the fraction used by inference.

| Machine | 1 worker | 2 workers | 4 workers | 8 workers | 20 workers |
|---|---:|---:|---:|---:|---:|
| M2 Max | 96.75 | 144.97 | 170.79 | **179.22** | — |
| i7-12700 | 18.04 | 23.91 | **35.16** | 32.90 | 32.11 |

### Grouped-query attention

Queries in the same group share a key and value head. The packed path decodes each selected row once per group. It reuses that row for every associated query, with separate score columns and a private row per group. Each worker owns complete groups, retaining the original accumulation order. The first prototype allocated 128 bytes when capturing mutable cache objects. Passing only the backing arrays and integer format codes removed this allocation.

The following isolated measurements use 32 query heads, eight KV heads, dimension 128 and eight Julia threads. Each ratio compares against serial attention reading packed KV independently per query. Columns show 128 / 512 / 2,048 positions.

| Machine | Cache | Reuse only | Reuse plus parallel groups |
|---|---|---|---|
| i7-12700 | Q4 | 1.91× / 1.93× / 1.93× | 6.64× / 6.45× / 7.36× |
| i7-12700 | Q5 | 2.63× / 2.64× / 2.70× | 9.99× / 10.45× / 10.61× |
| i7-12700 | Q2 | 2.12× / 2.11× / 2.05× | 8.44× / 8.44× / 8.44× |
| M2 Max | Q4 | 1.74× / 1.78× / 1.78× | 12.35× / 12.44× / 11.40× |
| M2 Max | Q5 | 1.95× / 1.97× / 1.98× | 14.60× / 13.94× / 13.30× |
| M2 Max | Q2 | 1.77× / 1.80× / 1.86× | 13.09× / 13.06× / 12.35× |

The Intel measurements used an in-memory harness with the same kernels and a per-group reference loop. The Mac measurements above use the checked-in benchmark. Both use a median of 11 timed rounds after two warm-up rounds. Execution order alternates. The full model uses 24 query heads, two KV heads and a head dimension of 256.

### End-to-end impact of grouped-query attention

| KV cache | Before, ms/token | After, ms/token | First pass gain | Reverse-order gain |
|---|---:|---:|---:|---:|
| Q4 | 16.32 | 14.14 | +15.4% | +6.7% |
| Q5 | 17.21 | 14.36 | +19.9% | +9.5% |
| Q2 | 16.59 | 14.46 | +14.7% | +6.1% |

Both orders favored the new implementation. Absolute timings varied substantially between runs. The comparison uses paired medians within each run. The reference already includes the packed cache optimizations. F16, F32 and Q8 retain the previous implementation because trial parallelization gave inconsistent results across group counts.

The workspace reserves one Float32 score per query head and position plus one decoded row per KV group. For grouped heads this costs up to `4 × (query_heads × context + kv_heads × head_dim)` bytes for score storage per workspace. Parallel execution requires multiple KV groups, multiple Julia threads and at least 2,048 selected positions times head dimension. Shorter contexts still reuse packed rows serially.

## Repeat measurements with RustingStrata fixtures available

The CPU suite passed all 5,524 checks. The 16 pairs of raw bytes and decoded Float32 values came from [RustingStrata at 01528073](https://github.com/RustingStudio/RustingStrata/tree/0152807336ce804ea2f18a2047bc5f462b5ab35e/tests/fixtures). All 32 files matched their Git blob IDs. The suite compares decoded weights with a tolerance of 1e-6 using a denominator of at least one.

### Fixture-based projection benchmark

The AArch64 benchmark repeats each fixture row 512 times. It compares a staged Julia implementation (decode a whole row, then take its dot product) with the fused Julia kernel. The expected dot product uses the Rust fixture's Float32 weights and Julia's reduction order. This does not time the Rust implementation. Both paths matched the expected output exactly and recorded zero bytes after warm-up.

| Format | Columns | Staged, µs | Fused, µs | Throughput ratio across four runs |
|---|---:|---:|---:|---:|
| Q4_K | 2,048 | 275.96 | 355.67 | 0.775–0.777× |
| Q5_K | 2,048 | 674.33 | 620.21 | 1.084–1.127× |
| Q6_K | 512 | 257.33 | 168.42 | 1.525–1.528× |

Times are first-run medians over 11 rounds on one CPU thread. **Q4_K lost about 22% throughput** in this test. The earlier synthetic comparison used the previous decoder partition as its baseline. The new benchmark uses a dedicated staged loop with a fixed 256-element block and repeated fixture rows. The difference in results warrants testing on representative production matrices before assuming that fusion always helps.

### Repeated attention and model benchmarks

The Rust fixtures check projections. Attention still uses seeded synthetic data, and the model run still uses the same checksum-verified GGUF. Both were rerun separately on the M2 Max. Absolute timings varied, particularly for threaded attention.

| KV cache | Parallel attention speedup at 128 / 512 / 2,048 positions | First pass, ms/token before → after | Reverse pass, ms/token before → after | Model throughput gain |
|---|---|---|---|---:|
| Q4 | 5.52× / 5.21× / 2.96× | 25.43 → 22.28 | 31.02 → 28.59 | 8.5–14.1% |
| Q5 | 6.16× / 6.05× / 1.50× | 28.84 → 25.51 | 30.19 → 27.53 | 9.7–13.0% |
| Q2 | 5.89× / 5.83× / 5.33× | 28.47 → 26.13 | 28.65 → 25.39 | 8.9–12.8% |

All six 128-token runs matched the pre-GQA version for logits, tokens and state. No measured step allocated after a separate 16-token warm-up. At 2,048 positions with Q5, serial reuse alone reached 1.91×, faster than the parallel result in this repeat.

## Reproduction and final checks

From the repository root, use Julia 1.13.6 with the package dependencies available. The attention benchmark generates seeded inputs in memory and needs no model download.

```sh
julia --project -e 'using Pkg; Pkg.instantiate()'
julia --project --startup-file=no -t8 benchmark/attention.jl
```

The test suite and the separate AArch64 projection benchmark use the [RustingStrata quantization fixtures](https://github.com/RustingStudio/RustingStrata/tree/0152807336ce804ea2f18a2047bc5f462b5ab35e/tests/fixtures). The default path is `reference/RustingStrata/tests/fixtures`. To use an existing checkout, set `RUSTINGSTRATA_FIXTURES` to its `tests/fixtures` directory. The following optional setup downloads only the 32 required data files and removes them on exit. Neither the tests nor the benchmarks fetch anything automatically.

```sh
(
  set -eu
  rev=0152807336ce804ea2f18a2047bc5f462b5ab35e
  base="https://raw.githubusercontent.com/RustingStudio/RustingStrata/$rev/tests/fixtures"
  fixtures=$(mktemp -d)
  trap 'rm -rf "$fixtures"' EXIT
  export RUSTINGSTRATA_FIXTURES="$fixtures"
  for name in F32 BF16 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ2_XS IQ3_XXS IQ4_XS TQ1_0 TQ2_0 TQ2_T TQK6 TQK7
  do
    for ext in raw f32
    do
      curl -fsSL "$base/$name.$ext" -o "$fixtures/$name.$ext"
    done
  done
  julia --project --startup-file=no -t8 test/runtests.jl
  # The fused projection benchmark requires AArch64.
  julia --project --startup-file=no -t1 benchmark/projections.jl
)
```

The attention benchmark prints seconds and throughput ratios. It checks every output against the per-query reference and asserts zero measured bytes after warm-up. For full-model comparisons the input was [micro-qwen4exp-realqsa-Q4_K_M.gguf](https://huggingface.co/Lynxpda/micro-qwen4exp) with SHA-256 `40e3bd490e347bec096f080bf41550d4ca873fb205557ab4624ebb5af6fcaa37`. The timing included decoding and top-k sampling. Compare only runs with the same weights, KV format, thread count and prompt length.

- All 24 differential scenarios matched the preceding implementation. New tests include mixed KV formats, sparse positions and wraparound.
- Julia compiled the parallel Q4 path at token eight in a cold run, recording 587,008 bytes. Two subsequent 128-token runs recorded zero bytes during the measured steps. Warm both serial and parallel paths before measuring steady-state allocations.
- JET and AllocCheck both reported zero findings for the individual group worker, key dot product and value accumulation. The parallel wrapper retained five JET reports and 70 AllocCheck findings including one potential dynamic call. Full hybrid decoding retained five and 86 respectively, including two potential dynamic calls. Zero dynamic dispatch has only been verified for the isolated numerical kernels.
- The Mac CPU suite passed all **5,524 checks**, including 32 checks across 16 RustingStrata fixture pairs. GPU validation remains outstanding. Precompilation warned that the optional x86_64 Linux target was unavailable on the ARM Mac. Intel measurements ran natively on Zorin.
- The package also registers the CUDA extension and routes expert misses to the CPU when GPU staging has no slots. No GPU speedup is claimed.

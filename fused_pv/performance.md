# Single-device fused P + V

The primary benchmark uses [run.sh](../run.sh) with top-32 selection and
192-wide P and V tables. At 8,192 tokens, MIX took **213.76 µs hot** and
**299.29 µs cold**, compared with 285.38 and 385.42 µs for fused L20 CUDA.
Fused L20 led through 4,096 tokens hot and 2,048 tokens cold.

Each time is a median of ten measurements after five warmups, in µs.
The inputs are synthetic and match across devices by SHA-256. The original
implementations sum active device tasks per call. Each fused implementation
uses one launch. Timing starts at shuffled IDs, queries and router scores
and excludes routing, projections and host overhead. Hot calls reuse inputs.
Cold calls follow a 512 MiB scratch negation, excluded from timing. This
places pressure on the cache without guaranteeing complete eviction.

Profiles are top-K / P width / V width. See [build and test commands](README.md).
Both ratios use A5 MIX time as the denominator. A value above 1× in the
L20 fused / MIX column means A5 MIX was faster than fused L20 CUDA.

## Primary benchmark — 32/192/192

### Hot cache

| Tokens | A5 PyTorch | A5 AIV | A5 MIX | L20 original | L20 fused | PyTorch / MIX | L20 fused / MIX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21.97 | 3.62 | 4.51 | 10.08 | 1.78 | 4.87× | 0.39× |
| 32 | 24.59 | 4.41 | 6.26 | 12.53 | 1.86 | 3.93× | 0.30× |
| 256 | 36.59 | 11.12 | 11.88 | 17.25 | 4.10 | 3.08× | 0.34× |
| 512 | 47.25 | 17.84 | 17.99 | 24.96 | 6.45 | 2.63× | 0.36× |
| 1,024 | 70.96 | 33.98 | 31.56 | 43.04 | 10.08 | 2.25× | 0.32× |
| 2,048 | 152.18 | 67.86 | 57.79 | 69.81 | 17.47 | 2.63× | 0.30× |
| 4,096 | 327.09 | 148.79 | 109.69 | 180.20 | 82.50 | 2.98× | 0.75× |
| 8,192 | 658.75 | 302.30 | 213.76 | 614.05 | 285.38 | 3.08× | 1.34× |

### Cold cache

| Tokens | A5 PyTorch | A5 AIV | A5 MIX | L20 original | L20 fused | PyTorch / MIX | L20 fused / MIX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25.78 | 4.63 | 4.84 | 14.42 | 3.33 | 5.33× | 0.69× |
| 32 | 29.40 | 6.64 | 6.44 | 23.07 | 5.58 | 4.56× | 0.87× |
| 256 | 54.94 | 23.81 | 19.94 | 52.69 | 17.57 | 2.76× | 0.88× |
| 512 | 81.15 | 39.90 | 34.69 | 79.54 | 29.87 | 2.34× | 0.86× |
| 1,024 | 131.69 | 74.61 | 64.71 | 135.41 | 54.05 | 2.04× | 0.84× |
| 2,048 | 218.56 | 135.49 | 116.58 | 228.82 | 103.22 | 1.87× | 0.89× |
| 4,096 | 376.44 | 231.57 | 193.39 | 410.41 | 198.49 | 1.95× | 1.03× |
| 8,192 | 710.82 | 383.23 | 299.29 | 739.55 | 385.42 | 2.38× | 1.29× |

<details>
<summary>Secondary benchmark — 16/512/512 (ModelConfig defaults)</summary>

At 8,192 tokens MIX took 188.19 µs hot and 292.98 µs cold, compared with
319.32 and 443.77 µs for fused L20 CUDA.

### Hot cache

| Tokens | A5 PyTorch | A5 AIV | A5 MIX | L20 original | L20 fused | PyTorch / MIX | L20 fused / MIX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21.52 | 4.38 | 4.49 | 13.12 | 2.24 | 4.79× | 0.50× |
| 32 | 24.94 | 5.79 | 4.97 | 15.82 | 2.40 | 5.02× | 0.48× |
| 256 | 40.33 | 13.88 | 8.43 | 19.06 | 4.85 | 4.79× | 0.58× |
| 512 | 52.16 | 22.34 | 11.88 | 27.43 | 7.73 | 4.39× | 0.65× |
| 1,024 | 82.02 | 42.09 | 20.07 | 49.94 | 13.07 | 4.09× | 0.65× |
| 2,048 | 178.56 | 80.48 | 38.05 | 80.98 | 23.28 | 4.69× | 0.61× |
| 4,096 | 398.33 | 166.69 | 81.01 | 325.98 | 142.53 | 4.92× | 1.76× |
| 8,192 | 812.74 | 344.63 | 188.19 | 651.04 | 319.32 | 4.32× | 1.70× |

### Cold cache

| Tokens | A5 PyTorch | A5 AIV | A5 MIX | L20 original | L20 fused | PyTorch / MIX | L20 fused / MIX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 26.44 | 5.75 | 4.35 | 21.89 | 3.71 | 6.08× | 0.85× |
| 32 | 30.39 | 7.26 | 6.23 | 29.44 | 6.06 | 4.88× | 0.97× |
| 256 | 57.61 | 24.36 | 18.06 | 78.13 | 21.22 | 3.19× | 1.17× |
| 512 | 84.07 | 40.45 | 31.20 | 93.30 | 35.86 | 2.69× | 1.15× |
| 1,024 | 141.94 | 73.65 | 57.41 | 164.40 | 64.42 | 2.47× | 1.12× |
| 2,048 | 238.07 | 135.67 | 104.35 | 271.85 | 121.59 | 2.28× | 1.17× |
| 4,096 | 440.98 | 240.48 | 182.81 | 473.31 | 239.33 | 2.41× | 1.31× |
| 8,192 | 869.14 | 418.18 | 292.98 | 757.57 | 443.77 | 2.97× | 1.51× |

</details>

## Correctness

The reference is the original CUDA P, score scaling and V sequence on L20.
All three kernels passed 37 cases at 192 and 29 at 512 with absolute and
relative tolerances of 0.016. Tests covered every layer offset, wraparound,
duplicate IDs, zero scores, independent output halves and partial tiles.
Errors are maxima across cases. Agreement counts equal BF16 elements.

| Shape | Kernel | Max absolute error | Worst relative L2 | Exact agreement |
|---|---|---:|---:|---:|
| 32/192/192 | L20 fused | 0.0004882812 | 0.00018 | 99.98028% |
| 32/192/192 | A5 AIV | 0.0004882812 | 9.34e-05 | 99.98303% |
| 32/192/192 | A5 MIX | 0.0004882812 | 9.29e-05 | 99.98462% |
| 16/512/512 | L20 fused | 0.0004882812 | 0.000273 | 99.99113% |
| 16/512/512 | A5 AIV | 0.0009765625 | 0.000273 | 99.98885% |
| 16/512/512 | A5 MIX | 0.0009765625 | 0.000273 | 99.98935% |

## Regression check for 32/192/192

Each generalized kernel produced identical BF16 results to its frozen
predecessor in all 37 cases. The measured device instructions also matched
byte for byte. A separate run alternated old and new execution order on
shared inputs, output and stream. Each size uses ten retained calls per
implementation. Positive changes indicate slower execution. The median
change is taken across the eight per-size percentage changes.

| Kernel | Cache | Median change | Old 8K (µs) | New 8K (µs) | 8K change |
|---|---|---:|---:|---:|---:|
| A5 AIV | hot | +0.64% | 302.19 | 303.42 | +0.40% |
| A5 AIV | cold | -0.31% | 381.01 | 382.70 | +0.44% |
| A5 MIX | hot | -0.07% | 215.08 | 215.48 | +0.19% |
| A5 MIX | cold | -1.08% | 299.80 | 300.16 | +0.12% |
| L20 fused | hot | +0.12% | 285.48 | 285.42 | -0.02% |
| L20 fused | cold | +0.19% | 388.27 | 388.71 | +0.12% |

The largest individual slowdown was AIV at 32 tokens cold, from 6.72 to
7.04 µs (+4.86%). Across all three kernels, hot and cold, the observed
changes at 1,024 tokens and above ranged from −2.48% to +1.00%. These
measurements show no consistent slowdown. They do not establish a latency
guarantee for every input. The paired measurements and the standalone tables
come from separate runs.

<details>
<summary>Per-size changes in median device time</summary>

| Tokens | AIV hot | AIV cold | MIX hot | MIX cold | CUDA hot | CUDA cold |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | +1.89% | -4.07% | +1.33% | -2.71% | +0.03% | -1.95% |
| 32 | +2.75% | +4.86% | -4.13% | -1.29% | +0.00% | -1.86% |
| 256 | +1.36% | -0.87% | +0.45% | -1.39% | +0.80% | +0.61% |
| 512 | +0.87% | +0.16% | -0.98% | -1.38% | +0.25% | +0.26% |
| 1,024 | -0.59% | -0.14% | -0.03% | +0.92% | +0.33% | 0.00% |
| 2,048 | -0.21% | -0.49% | -0.10% | -0.54% | -2.48% | +1.00% |
| 4,096 | -0.02% | -0.67% | -0.18% | -0.86% | +0.21% | +0.31% |
| 8,192 | +0.40% | +0.44% | +0.19% | +0.12% | -0.02% | +0.12% |

</details>

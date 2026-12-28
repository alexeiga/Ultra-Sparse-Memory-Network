# UltraMemV2 full router performance

Median active device time in µs for normalized X [T,768] through query
projection, LayerNorm, both selection stages and shuffle. Higher ratios
favor A5 (commercial Ascend 950) AscendC. The synthetic shared-query
configuration uses 1,138 keys per axis, D=192, two Tucker ranks and K=32.
P/V lookup, communication, FFN and host dispatch are excluded.

Five warmups precede ten measured calls. Cold calls follow a 512 MiB
scratch write excluded from timing. Each call sums device task durations
from msprof or CUDA kernel durations from Nsight Systems. AscendC caches
normalized keys for frozen weights. The PyTorch paths normalize them on
each call. The CUDA benchmark reshapes the two normalized queries into
one 384-wide pair before the repository inner product splits them.
See the [environment and reproduction steps](README.md).

## Hot cache

| Tokens | A5 PyTorch | A5 AscendC | L20 PyTorch | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 80.88 | 24.81 | 114.40 | 3.26× | 4.61× |
| 32 | 115.71 | 34.86 | 128.58 | 3.32× | 3.69× |
| 256 | 167.24 | 53.08 | 206.12 | 3.15× | 3.88× |
| 512 | 218.24 | 71.54 | 305.25 | 3.05× | 4.27× |
| 1,024 | 330.12 | 106.50 | 335.34 | 3.10× | 3.15× |
| 2,048 | 541.08 | 193.17 | 524.28 | 2.80× | 2.71× |
| 4,096 | 977.90 | 356.98 | 1013.42 | 2.74× | 2.84× |
| 8,192 | 1807.74 | 683.52 | 2368.83 | 2.64× | 3.47× |

## Cold cache

| Tokens | A5 PyTorch | A5 AscendC | L20 PyTorch | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 95.19 | 30.20 | 122.88 | 3.15× | 4.07× |
| 32 | 128.43 | 39.74 | 139.00 | 3.23× | 3.50× |
| 256 | 186.07 | 61.90 | 216.20 | 3.01× | 3.49× |
| 512 | 238.90 | 82.12 | 315.80 | 2.91× | 3.85× |
| 1,024 | 358.25 | 121.59 | 345.37 | 2.95× | 2.84× |
| 2,048 | 577.52 | 212.13 | 529.37 | 2.72× | 2.50× |
| 4,096 | 1018.35 | 375.92 | 1016.25 | 2.71× | 2.70× |
| 8,192 | 1840.36 | 711.22 | 2379.77 | 2.59× | 3.35× |

## Accuracy

A5 AscendC compared with each PyTorch backend. Overlap ignores ID order. Maximum absolute error covers both BF16 channels for shared IDs only.

| Tokens | A5 overlap | A5 max error | L20 overlap | L20 max error |
|---:|---:|---:|---:|---:|
| 1 | 100.0000% | 0 | 100.0000% | 0 |
| 32 | 100.0000% | 0 | 98.5352% | 0.0078125 |
| 256 | 99.9390% | 0 | 98.6084% | 0.0078125 |
| 512 | 99.9390% | 0 | 99.9084% | 0.0039062 |
| 1,024 | 99.9237% | 0 | 99.8535% | 0.0039062 |
| 2,048 | 99.9329% | 0 | 99.8856% | 0.0039062 |
| 4,096 | 99.9222% | 0 | 99.8924% | 0.0058594 |
| 8,192 | 99.9302% | 0 | 99.8947% | 0.0039062 |

The A5 audit verified both shortlist values and both channels of each
selected pair. The selected shortlist sets matched. Differences in final
A5 ID sets were tied at the Top-K cutoff, affecting 180 of 8,192 tokens
in the largest run. The L20 comparison shows cross-device numerical
differences as well. The observations apply to this fixture.

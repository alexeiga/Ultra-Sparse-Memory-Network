# UltraMemV2 full router performance

Median active device time in µs for normalized X [T,768] through query
projection, LayerNorm, both selection stages and shuffle. Higher ratios
favor the named Ascend C path on A5 (commercial Ascend 950). The synthetic shared-query
configuration uses 1,138 keys per axis, D=192, two Tucker ranks and K=32.
P/V lookup, communication, FFN and host dispatch are excluded.

Five warmups precede ten measured calls. Cold calls follow a 512 MiB
scratch write excluded from timing. Each call sums device task durations
from msprof or CUDA kernel durations from Nsight Systems. AscendC caches
normalized keys for frozen weights. The PyTorch paths normalize them on
each call. The CUDA benchmark reshapes the two normalized queries into
one 384-wide pair before the repository inner product splits them.
See the [environment and reproduction steps](README.md).

**Split** runs the default axis and pair kernels separately. **Fused**
runs both stages in one MIX launch and reads shortlisted records directly
with SIMD. Both use the same PyTorch projection and query normalization.
The comparison includes the scheduling and SIMD changes as well as fusion.

Split was faster at 1, 32, 512 and 1,024 tokens. Fused was faster at
256, 2,048, 4,096 and 8,192 tokens under both cache conditions. At 8,192
tokens the fused path reduced device time by 12.0% hot and 11.2% cold
relative to split.

## Hot cache

| Tokens | A5 PyTorch | A5 split | A5 fused | L20 PyTorch | A5 PyTorch / split | A5 PyTorch / fused | L20 / split | L20 / fused |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 82.22 | 24.77 | 27.40 | 114.02 | 3.32× | 3.00× | 4.60× | 4.16× |
| 32 | 115.08 | 34.69 | 44.97 | 128.23 | 3.32× | 2.56× | 3.70× | 2.85× |
| 256 | 167.38 | 53.91 | 48.16 | 205.68 | 3.10× | 3.48× | 3.82× | 4.27× |
| 512 | 218.88 | 71.41 | 77.97 | 304.57 | 3.07× | 2.81× | 4.27× | 3.91× |
| 1,024 | 329.11 | 106.88 | 108.94 | 334.62 | 3.08× | 3.02× | 3.13× | 3.07× |
| 2,048 | 537.31 | 191.82 | 170.57 | 525.37 | 2.80× | 3.15× | 2.74× | 3.08× |
| 4,096 | 978.58 | 353.59 | 322.02 | 1,010.43 | 2.77× | 3.04× | 2.86× | 3.14× |
| 8,192 | 1,821.24 | 681.09 | 599.29 | 2,369.42 | 2.67× | 3.04× | 3.48× | 3.95× |

## Cold cache

| Tokens | A5 PyTorch | A5 split | A5 fused | L20 PyTorch | A5 PyTorch / split | A5 PyTorch / fused | L20 / split | L20 / fused |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 95.26 | 30.26 | 34.92 | 122.42 | 3.15× | 2.73× | 4.05× | 3.51× |
| 32 | 129.00 | 39.94 | 49.50 | 138.76 | 3.23× | 2.61× | 3.47× | 2.80× |
| 256 | 185.51 | 61.94 | 60.23 | 216.37 | 2.99× | 3.08× | 3.49× | 3.59× |
| 512 | 241.22 | 82.34 | 93.32 | 316.82 | 2.93× | 2.58× | 3.85× | 3.39× |
| 1,024 | 357.81 | 121.59 | 126.77 | 345.78 | 2.94× | 2.82× | 2.84× | 2.73× |
| 2,048 | 573.18 | 211.28 | 191.20 | 530.09 | 2.71× | 3.00× | 2.51× | 2.77× |
| 4,096 | 1,014.51 | 375.60 | 347.73 | 1,017.48 | 2.70× | 2.92× | 2.71× | 2.93× |
| 8,192 | 1,848.23 | 710.53 | 630.68 | 2,378.86 | 2.60× | 2.93× | 3.35× | 3.77× |

## Accuracy

Split and fused returned identical ordered IDs and BF16 scores at every size. Both are compared with each PyTorch backend below. Overlap ignores ID order. Maximum absolute error covers both BF16 channels for shared IDs only.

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

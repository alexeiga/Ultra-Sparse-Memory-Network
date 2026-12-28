# UltraMemV2 P and V performance

One shard of the four-way configuration, BF16, top-32, P64 and V192. All three implementations used identical inputs verified by SHA-256. See the [tested environment and commands](README.md#benchmarks).

## Combined P + V performance

Times in µs are sums of the separately measured P and V medians. They exclude routing, communication, gating and host overhead. Both ratios divide by Ascend C time. A value above 1× means Ascend C was faster.

### Hot cache

| Tokens | A5 PyTorch | A5 Ascend C | L20 CUDA | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 54.50 | **7.34** | 3.71 | 7.42× | 0.51× |
| 32 | 72.71 | **8.77** | 4.03 | 8.29× | 0.46× |
| 256 | 101.37 | **11.45** | 5.23 | 8.85× | 0.46× |
| 512 | 116.98 | **16.04** | 6.94 | 7.29× | 0.43× |
| 1,024 | 130.07 | **22.20** | 12.26 | 5.86× | 0.55× |
| 2,048 | 172.23 | **36.46** | 19.36 | 4.72× | 0.53× |
| 4,096 | 271.60 | **65.76** | 32.77 | 4.13× | 0.50× |
| 8,192 | 481.91 | **122.69** | 60.69 | 3.93× | 0.49× |

### Cold cache

| Tokens | A5 PyTorch | A5 Ascend C | L20 CUDA | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 72.03 | **7.84** | 8.19 | 9.19× | 1.05× |
| 32 | 90.93 | **10.44** | 10.83 | 8.71× | 1.04× |
| 256 | 128.91 | **17.16** | 19.02 | 7.51× | 1.11× |
| 512 | 150.13 | **23.70** | 22.38 | 6.33× | 0.94× |
| 1,024 | 172.66 | **34.47** | 34.18 | 5.01× | 0.99× |
| 2,048 | 224.07 | **51.14** | 40.18 | 4.38× | 0.79× |
| 4,096 | 324.52 | **85.44** | 52.64 | 3.80× | 0.62× |
| 8,192 | 525.38 | **149.84** | 81.42 | 3.51× | 0.54× |

## Individual kernel performance

Each median uses ten measurements after five warmups. A5 PyTorch sums active device tasks per call. Ascend C and L20 each run one fused kernel per operation. Hot calls reuse the same inputs. Cold calls follow an untimed 512 MiB scratch negation, which applies cache pressure without guaranteeing full eviction.

<details>
<summary>P — hot cache</summary>

| Tokens | A5 PyTorch | A5 Ascend C | L20 CUDA | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.07 | **3.46** | 1.98 | 5.51× | 0.57× |
| 32 | 22.94 | **4.05** | 2.18 | 5.67× | 0.54× |
| 256 | 32.56 | **4.55** | 2.42 | 7.16× | 0.53× |
| 512 | 42.30 | **7.21** | 2.88 | 5.87× | 0.40× |
| 1,024 | 40.63 | **9.32** | 5.47 | 4.36× | 0.59× |
| 2,048 | 54.32 | **16.00** | 8.21 | 3.39× | 0.51× |
| 4,096 | 80.67 | **28.09** | 12.70 | 2.87× | 0.45× |
| 8,192 | 128.26 | **52.64** | 22.45 | 2.44× | 0.43× |

</details>

<details>
<summary>P — cold cache</summary>

| Tokens | A5 PyTorch | A5 Ascend C | L20 CUDA | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 24.64 | **4.01** | 4.61 | 6.15× | 1.15× |
| 32 | 27.88 | **5.15** | 5.52 | 5.42× | 1.07× |
| 256 | 40.09 | **7.06** | 9.95 | 5.68× | 1.41× |
| 512 | 50.97 | **9.82** | 9.54 | 5.19× | 0.97× |
| 1,024 | 51.25 | **14.19** | 14.58 | 3.61× | 1.03× |
| 2,048 | 68.28 | **20.69** | 15.23 | 3.30× | 0.74× |
| 4,096 | 95.27 | **34.79** | 18.69 | 2.74× | 0.54× |
| 8,192 | 149.84 | **59.23** | 28.51 | 2.53× | 0.48× |

</details>

<details>
<summary>V — hot cache</summary>

| Tokens | A5 PyTorch | A5 Ascend C | L20 CUDA | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 35.42 | **3.88** | 1.73 | 9.14× | 0.45× |
| 32 | 49.77 | **4.72** | 1.86 | 10.54× | 0.39× |
| 256 | 68.81 | **6.90** | 2.82 | 9.98× | 0.41× |
| 512 | 74.69 | **8.83** | 4.06 | 8.46× | 0.46× |
| 1,024 | 89.45 | **12.88** | 6.78 | 6.94× | 0.53× |
| 2,048 | 117.91 | **20.45** | 11.15 | 5.76× | 0.55× |
| 4,096 | 190.94 | **37.67** | 20.07 | 5.07× | 0.53× |
| 8,192 | 353.65 | **70.05** | 38.24 | 5.05× | 0.55× |

</details>

<details>
<summary>V — cold cache</summary>

| Tokens | A5 PyTorch | A5 Ascend C | L20 CUDA | A5 PyTorch / AscendC | L20 / AscendC |
|---:|---:|---:|---:|---:|---:|
| 1 | 47.39 | **3.83** | 3.58 | 12.37× | 0.94× |
| 32 | 63.05 | **5.29** | 5.31 | 11.91× | 1.00× |
| 256 | 88.82 | **10.10** | 9.07 | 8.80× | 0.90× |
| 512 | 99.16 | **13.88** | 12.85 | 7.14× | 0.93× |
| 1,024 | 121.41 | **20.28** | 19.60 | 5.99× | 0.97× |
| 2,048 | 155.79 | **30.45** | 24.95 | 5.12× | 0.82× |
| 4,096 | 229.24 | **50.64** | 33.95 | 4.53× | 0.67× |
| 8,192 | 375.54 | **90.61** | 52.91 | 4.14× | 0.58× |

</details>

## Accuracy

The baseline for both A5 implementations is **the original fused CUDA kernels on NVIDIA L20**. Maximum absolute error and relative L2 are the worst values across eight sizes. Exact agreement counts equal BF16 elements across all sizes. Every case passed with absolute and relative tolerances of 0.016. Hot and cold outputs matched exactly within each implementation.

| Op | A5 implementation | Max absolute error | Relative L2 | Exact agreement |
|---|---|---:|---:|---:|
| P | PyTorch | 0.0078125 | 1.91e-06 | 99.998260% |
| P | Ascend C | 0.0078125 | 1.91e-06 | 99.998260% |
| V | PyTorch | 0.03125 | 7.3e-06 | 99.999815% |
| V | Ascend C | 0.03125 | 7.3e-06 | 99.999815% |

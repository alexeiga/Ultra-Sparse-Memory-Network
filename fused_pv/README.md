# Single-device UltraMemV2 P + V forward

One lookup launch for both memory tables, with the gate and two router score
channels kept on chip. This standalone experiment does not modify model dispatch.

[Hardware results](performance.md) cover correctness against original CUDA,
hot and cold latency, and the comparison with the previous 192-wide kernels.

| Tested environment | A5 (commercial Ascend 950) | NVIDIA L20 |
|---|---|---|
| PyTorch | 2.10.0+cpu | 2.8.0a0+34c6371d24.nv25.08 |
| torch_npu | 2.10.0.post7 | — |
| Toolkit | CANN 9.2.0 | CUDA 13.0 |

| Profile | Top-K | P / V | Table rows | Layer rows | Columns per score |
|---|---:|---:|---:|---:|---:|
| [run.sh](../run.sh) | 32 | 192 / 192 | 2,592,000 | 1,295,044 | 96 |
| [ModelConfig defaults](../olmo/config.py) | 16 | 512 / 512 | 196,608 | 196,249 | 256 |

Each [profile](shapes.py) specializes the dimensions at build time. Token count
and offset vary at runtime. The sharded path has a cross-rank reduction between
P and V and is outside the scope of this operator.

## Build and call

From the repository root use a clean build directory for the selected toolchain.

```sh
python -m fused_pv.build cuda   # L20, sm_89
python -m fused_pv.build npu    # A5 (commercial Ascend 950), Ascend950PR_9579
python -m fused_pv.tests.host
```

For NPU set TASK_QUEUE_ENABLE=0 before importing torch_npu. Build only the target
needed on each host. The Python wrapper does not JIT compile or fall back.

```python
import torch
from fused_pv import fused_lookup

with torch.inference_mode():
    result = fused_lookup(ids, p, v, query, scores, offset=offset, backend="mix")
```

Use valid shuffled INT64 IDs [T,K] in [0,layer_rows), BF16 tables [N,D],
BF16 query [T,D], BF16 scores [T,K,2] and a row offset in [0,N). Use finite
values on one device, contiguous with 16-byte aligned bases. Output is BF16
[T,D]. Optional out storage must be independent. No sentinel padding, group
expansion, GELU or gradients. The caller is responsible for valid IDs.

- [CUDA](cuda/kernel.cu) uses one block per token, 16 warps and 12 or 32 KiB
  of shared memory. Each warp processes two selections at K32 or one at K16.
- [AIV](ascendc/aiv.cpp) uses 16 or 32 lanes per ID, two tokens per VF and
  48 or 64 KiB of UB for partials. At D512 each lane of a token owns one final
  column, replacing the two-lane merge at D192.
- [MIX](ascendc/mix.cpp) overlaps SIMT P and Cube-side V gathers. Four tokens
  use 48 or 64 KiB of L0B. Double-buffered L0C uses 96 or 256 KiB. The wide
  profile reaches both limits. Fixpipe writes two diagonal strips per token.

## Validation and timing

Run each host with one visible device and a fresh output directory. The CUDA
baseline builds the two original CUDA extensions. Optionally use `--controls DIRECTORY` on
both check and time for frozen 192-wide libraries named `cuda.so`, `aiv.so` and `mix.so`.
These earlier binaries are separate experiment artifacts and are only needed
for the regression comparison.

```sh
# L20
export TORCH_CUDA_ARCH_LIST=8.9
python -m fused_pv.benchmarks.benchmark cuda check gpu
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite -o gpu/profile python -m fused_pv.benchmarks.benchmark cuda time gpu

# A5
export TASK_QUEUE_ENABLE=0
python -m fused_pv.benchmarks.benchmark npu check a5
msprof --output=./a5/tasks --task-time=on --application="python -m fused_pv.benchmarks.benchmark npu time a5"

# With both sets of results available
python -m fused_pv.benchmarks.compare a5 gpu
```

The comparison checks matching input hashes and compares all three kernels with
original CUDA. Timings are median active device times after five warmups and ten
measurements. Cold runs touch 512 MiB of scratch before each call, excluded
from timing. The same inputs are reused in hot runs. Cache eviction is not guaranteed.

For a separate regression check, profile
`python -m fused_pv.benchmarks.pairs npu controls` or
`python -m fused_pv.benchmarks.pairs cuda controls` with the same tools and
fresh output paths. Each round alternates the two binary versions on shared
buffers, reversing which one runs first. Discard the first five rounds.

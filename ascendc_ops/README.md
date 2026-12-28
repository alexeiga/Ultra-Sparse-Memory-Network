# UltraMemV2 Ascend C forward operators

For the standalone two-stage router, see the [router guide](router/README.md) and [full-router results](router/performance.md).

The P and V operators below run on one memory shard of A5 (commercial Ascend 950).
They are standalone. Importing the package does not compile CUDA extensions,
patch the model, or change the default PyTorch execution path.

[The four-way training recipe](../run_ultramem_v2.sh) uses top-32 selection,
P width 256 and V width 768. Each rank therefore uses P64 and V192.
The operators implement inference only. They do not implement backward or
collective communication.

## Build and check

Use a configured CANN environment with ASCEND_HOME_PATH, CMake, the Ascend C
compiler, llvm-objdump, readelf, PyTorch and torch_npu. The tested target is
Ascend950PR_9579 with CANN 9.2.0. Run from the repository root. Use a clean
build directory when changing the toolchain or kernel sources.

```sh
python -m ascendc_ops.tests.check_geometry
python ascendc_ops/build.py p:32:64 v:32:192
TASK_QUEUE_ENABLE=0 python -m ascendc_ops.tests.compare
```

The comparison checks that both native builds are installed and compares
their outputs with [the PyTorch helpers](../olmo/pytorch_kernels.py) at
26 token counts. It also checks sentinel and wrapping cases via fallback.
Use TASK_QUEUE_ENABLE=0 before importing torch_npu in the calling process.
The ctypes launcher submits directly to the current NPU stream.

For broader checks start with a fresh build directory. Run
`python ascendc_ops/build.py` without arguments for the default 22 shapes,
then `TASK_QUEUE_ENABLE=0 python -m ascendc_ops.tests.validate`. Optionally build
the remaining shapes with `python ascendc_ops/build.py grid` and run
`TASK_QUEUE_ENABLE=0 python -m ascendc_ops.tests.check_grid`. The grid check
disallows fallback. The builder refuses to overwrite existing CMake builds.

## Call from an inference process

```python
import torch
from ascendc_ops.lookup import gate, values

# Inputs are on the same NPU. T is the number of rows after exchange.
# ids [T,32], query [T,64], p_table [N,64], v_table [N,192].
with torch.inference_mode():
    p_local = gate(ids, p_table, query, layer_rows=16384, offset=49152)
    # The caller reduces p_local across ranks and applies the model's
    # activation and router weights to produce BF16 scores [T,32].
    v_local = values(ids, v_table, scores, layer_rows=16384, offset=49152)
```

P returns BF16 partial scores of shape [T,K]. V accepts one score per ID
and returns four concatenated groups of shape [T,4D]. The caller owns the
input and output exchanges. For the example, N is 262144 and the offset is
in rows. No parameter conversion is required for contiguous BF16 tables.

## Dispatch and input contract

- Use finite BF16 tables, queries and scores, and INT32 IDs. All inputs must
  be on the same NPU. The layer view must be contiguous and 32-byte aligned.
- The caller guarantees nonnegative IDs and V IDs below 4 × layer_rows unless
  explicitly supplying a padding sentinel. The launcher does not scan IDs.
  It treats −1 as reserved in the fallback. Pass padding_idx whenever a
  sentinel can occur. Do not pass training tensors requiring gradients.
- K ranges from 1 through 128. The launcher pads K to a multiple of 16 using
  ID zero, crops P and gives additional V entries zero score. Widths must be
  multiples of 16 up to 256 for P and 768 for V.
- [The launcher](lookup.py) uses [tiling.py](tiling.py) to select a compiled operator by operation, padded K
  and local width. Token count is dynamic. A nonwrapping power-of-two layer
  uses a zero-copy table view and runtime mask and shift. Explicit sentinels,
  wrapping layers, non-power-of-two layers and missing builds use PyTorch.
  Invalid shapes or a mismatched library hash raise errors.
- [The shared MIX kernel](mix.h) processes four tokens per batch. SIMT and
  Cube-side MTE2 gather complementary rows into double-buffered L1. Cube
  accumulates in FP32 and Fixpipe writes the diagonal output blocks. P tiles
  independent selections. V tiles output columns. Only the selected schedule
  is compiled for a given shape.

## Benchmarks

[CUDA-reference accuracy and hot and cold timings](performance.md) cover
eight token counts from 1 to 8,192 for one shard of the four-way recipe.

| Environment | A5 (commercial Ascend 950) | NVIDIA L20 |
|---|---|---|
| PyTorch | 2.10.0+cpu | 2.8.0a0+34c6371d24.nv25.08 |
| torch_npu | 2.10.0.post7 | — |
| Toolkit | CANN 9.2.0 | CUDA 13.0 |

Run from the repository root with one visible device. Build P64 and V192
on A5 first. Use fresh output directories for each run.

```sh
# A5
export TASK_QUEUE_ENABLE=0
python -m ascendc_ops.benchmarks.benchmark npu check a5
msprof --output=./a5/tasks --task-time=on --application="python -m ascendc_ops.benchmarks.benchmark npu time a5"

# L20
export TORCH_CUDA_ARCH_LIST=8.9
python -m ascendc_ops.benchmarks.benchmark cuda check l20
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite -o l20/um python -m ascendc_ops.benchmarks.benchmark cuda time l20

# Bring both result directories together on a host with PyTorch.
python -m ascendc_ops.tests.accuracy a5 l20
python -m ascendc_ops.benchmarks.compare a5 l20
```

The last command checks the input hashes, native kernel names and sample
counts, then regenerates `ascendc_ops/performance.md`.

## Limitations

- Build the required shapes before inference. A missing specialization can
  silently route a supported call to PyTorch. Check the native builds before
  timing. The current direct launcher requires `TASK_QUEUE_ENABLE=0`.
- The model still uses its original helpers. Standalone checks do not verify
  distributed execution, model accuracy or end-to-end speedup. V accepts one
  score per selected ID on each rank.
- Native calls have no autograd rule. Keep training on the existing path
  until the backward and optimizer checks below pass.

## TODO

### Lazy compilation (JIT)

- [ ] On the first eligible call, reuse a verified binary or invoke the
  existing CANN build for that shape. Keep explicit builds and add a warmup
  option for graph capture and latency-sensitive inference.
- [ ] Cache by operation, padded K, local width, source and build flags,
  compiler and CANN identity, and target SoC. Reuse binaries across token
  counts. Lock each cache entry, recheck after locking and publish completed
  builds atomically so ranks sharing a cache can start together.
- [ ] Test concurrent startup, cache invalidation and build failures. Make
  fallback visible and allow benchmark runs to require native execution.

### Four-shard model integration

- [ ] Add opt-in Ascend C dispatch at the P and V calls in
  [ImplicitValueExpansionParallel](../olmo/ultramem_layer_v2.py). Keep the
  existing CUDA and PyTorch paths. Preserve the input and output exchanges,
  the AllReduce between P and V, optional GELU and router weighting.
- [ ] Handle uneven ranks with valid dummy IDs, zero queries and scores, and
  output trimming. Check stream ordering and fall back for unsupported layouts.
- [ ] Compare outputs with an independent reference and run the same model
  inputs on four A5 ranks with PyTorch and Ascend C, and on L20 with CUDA.
  Check router IDs separately from lookup accuracy. Measure first-call cost,
  warm and cold kernel times, and end-to-end latency including communication.

### Backpropagation

- [ ] Wrap the native forwards in PyTorch autograd functions. Start with
  PyTorch backward formulas for P query gradients, V score gradients and
  both table gradients. Sum repeated row contributions and exclude padding.
- [ ] Support BF16 working weights and FP32 accumulation into `main_grad`
  when present. Follow the [training loop](../olmo/train.py) and avoid
  returning a second copy of a gradient already accumulated in place.
- [ ] Check gradients against PyTorch, including duplicate IDs and uneven
  ranks. Verify distributed reduction, microbatch accumulation and an
  optimizer step before enabling training.
- [ ] Review the separate [Product Key Memory Triton implementation](../olmo/product_key/xformer_embeddingbag.py#L408)
  before designing P and V table gradients. Compare how
  [reverse indices](../olmo/product_key/xformer_embeddingbag.py#L346) (the default)
  and [atomics or locks](../olmo/product_key/xformer_embeddingbag.py#L218)
  accumulate updates to repeated rows. Account for UltraMemV2's layer offsets
  and V output groups when adapting these algorithms.
- [ ] Profile backward before replacing it with Ascend C. Evaluate adapting
  V for P query gradients, P for grouped V score gradients, and FP32
  scatter-add for table gradients. Measure contention on frequently used rows.

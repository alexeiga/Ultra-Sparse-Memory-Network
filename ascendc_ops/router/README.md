# UltraMemV2 inference router

By default, two standalone Ascend C kernels run on A5 (commercial Ascend 950). The
[benchmark](performance.md) compares split and fused execution from normalized
X to shuffled IDs and two scores per ID. The model forward path is unchanged.

```text
normalized X [T,768]
        │ PyTorch query projection + LayerNorm
        ▼
query [T,2,192] ──────── normalized keys [2,1138,192,2]
        │
        ▼
router_axes (Cube + Vector)  ◄── shortlist coefficients [2,2]
        │
        ▼
two shortlists [2,T,32]     each record holds a key ID and two BF16 dot products
        │
        ▼
router_pairs (Vector)       ◄── Tucker cores [2,2,2] and shuffle [1138²]
        │
        ├── router_ids    [T,32]   INT64
        └── router_scores [T,32,2] BF16
```

[Axes](axes.cpp) assigns each axis of a 16-token tile to a separate Cube
job. Fixpipe sends eight rows to each of two Vector cores. SIMD combines the
rank products for selection. The winning records retain the original dots.

[Pairs](pairs.cpp) forms K² candidates, computes both Tucker scores with
SIMD and ranks each pair by their BF16 sum. Only the K winners need a
shuffled ID. The two individual scores are returned for use by P and V.

Both kernels use the same [Top-K helper](topk.h). It rounds the sort width
to 128, drops all but the first 32 elements of each sorted 128-element group
before merging, and uses Vector-only barriers inside the sort. The two
kernels exchange packed shortlists through device memory.

## Build and use

From the repository root, select a CANN environment with CMake and BiSheng.
The tested configuration uses `Ascend950PR_9579`, CANN 9.2.0, PyTorch
2.10.0+cpu and torch_npu 2.10.0.post7. Set `TASK_QUEUE_ENABLE=0` before
starting Python for direct launches on the current NPU stream.

```sh
export TASK_QUEUE_ENABLE=0
python -m ascendc_ops.router.build
python -m ascendc_ops.tests.test_router
```

```python
from ascendc_ops.router import Router

# Once per layer, with detached weights on one NPU.
router = Router(normalized_keys, uv, cores, shuffle, k=32)
# Each call follows query projection and per-axis normalization.
router_ids, router_scores = router(query)
```

- Use BF16 normalized keys [2,N,D,2], coefficients [rank,axis] and cores
  [channel,rank,rank]. Pass an INT64 permutation of length N². Rebuild the
  snapshot when any weights or the shuffle change.
- Queries are contiguous BF16 [T,2,D], aligned to 32 bytes, on the same
  device. Use finite values with representable intermediates. The operator
  accepts partial tiles and empty batches.
- One head, two axes, two ranks sharing the same query per axis and two
  score channels. N ranges from 1 to 1,536. D is a multiple of 16 through
  512. K ranges from 1 to min(32,N). These dimensions are runtime parameters.
- Each rank can route local tokens before memory-parallel communication.
  The four-way training recipe uses a different query projection. This API
  expects the shared-query layout and does not adapt that recipe automatically.

## Optional fused router

After rebuilding, call `router.fused(query)` with the same normalized input
to get the same pair of outputs. The [experimental MIX kernel](fused.cpp)
assigns both axes of 16 tokens to one Cube group. Its Vector cores keep the
shortlists in UB and rerank four tokens at a time. K=16 and K=32 use direct
SIMD gathers. Other supported K values use the general candidate expansion.

The fused schedule offers less parallelism for small batches. Use
`router(query)` for the default split schedule or `router.fused(query)` for
the fused schedule. There is no automatic dispatch between the two paths.

## Limitations and TODO

Inference only. Model dispatch, checkpoint lifecycle, rank-specific query
handling, auxiliary training losses and backward are outside this package.
Tied Top-K scores can select different IDs and therefore different memory rows.
Router score agreement does not establish downstream model accuracy.

## Reproduce the benchmark

The PyTorch references use the retrieval method from
[the model](../../olmo/ultramem_layer_v2.py) in isolation. They require
einops (tested with 0.8.1). The L20 run used PyTorch
2.8.0a0+34c6371d24.nv25.08 and CUDA 13.0. Generate one synthetic fixture
and copy that same file to both hosts. Use empty output folders.

```sh
m=ascendc_ops.benchmarks.benchmark_router
python -m "$m" fixture fixture.pt

# A5
export TASK_QUEUE_ENABLE=0
mkdir -p a5
python -m ascendc_ops.tests.test_router --fixture fixture.pt
# ascendc selects the default split path. fused selects the single MIX launch.
for b in npu ascendc fused; do
    python -m "$m" "$b" fixture.pt --check "a5/$b.pt"
    msprof --output="a5/$b" --task-time=on --application="python -m $m $b fixture.pt"
done

# L20
mkdir -p gpu
python -m "$m" cuda fixture.pt --check gpu/cuda.pt
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --export=sqlite \
    -o gpu/time python -m "$m" cuda fixture.pt

# With both result folders on the same host
python -m ascendc_ops.benchmarks.router_results a5 gpu
```

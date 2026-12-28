"""Run with python -m ascendc_ops.benchmarks.benchmark from the repository root."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

SIZES = (1, 32, 256, 512, 1024, 2048, 4096, 8192)
N, L, K = 262144, 16384, 32
OFFSET = 3 * L
WARMUP, SAMPLES = 5, 10


def fixtures():
    # Generate on the host in identical order for both PyTorch versions.
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    tables = {"p": rand(N, 64), "v": rand(N, 192)}
    for t in SIZES:
        ids = torch.randint(4 * L, (t, K), dtype=torch.int32, generator=rng)
        ids[0, :5] = torch.tensor([0, L, 2 * L, 4 * L - 1, 0])
        for op, other in (("p", rand(t, 64)), ("v", rand(t, K))):
            yield op, t, ids, tables[op], other


def operators(device):
    if device == "cuda":
        from .cuda import extensions
        print(torch.cuda.get_device_properties(0), torch.version.cuda)
        libs = extensions()
        return {"L20": {
            "p": lambda i, w, x: libs["p"].forward(i, w, x, N, L, OFFSET, 1, 0, False),
            "v": lambda i, w, x: libs["v"].forward(i, w, x, N, L, OFFSET, 4, N, True),
        }}

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before starting Python")
    import torch_npu
    from ascendc_ops import lookup
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "olmo"))
    from pytorch_kernels import pytorch_fused_lookup, pytorch_xperf_glu

    torch.npu.set_device(0)
    print(torch.npu.get_device_name(0), torch_npu.__version__)

    def forbid_fallback(*args):
        raise RuntimeError("Expected native Ascend C execution")

    lookup._fallback = forbid_fallback
    return {
        "Ascend C": {
            "p": lambda i, w, x: lookup.gate(i, w, x, layer_rows=L, offset=OFFSET),
            "v": lambda i, w, x: lookup.values(i, w, x, layer_rows=L, offset=OFFSET),
        },
        "PyTorch": {
            "p": lambda i, w, x: pytorch_xperf_glu(i, w, x, N, L, OFFSET, 1, 0, False),
            "v": lambda i, w, x: pytorch_fused_lookup(i, w, x, N, N, L, OFFSET, 4, True),
        },
    }


@torch.inference_mode()
def run(device, mode, out):
    torch.set_num_threads(2)
    print("torch", torch.__version__)
    ops = operators(device)
    backend = getattr(torch, device)
    out.mkdir(parents=True, exist_ok=True)
    scratch = torch.randn(256 * 1024**2, dtype=torch.bfloat16, device=device)
    marker = torch.ones(64, device=device)
    hashes, outputs, tables = {}, {}, {}
    for op, t, ids, table, other in fixtures():
        if mode in ("p", "v") and (t != 2048 or mode != op):
            continue
        key = f"{op}_{t}"
        digest = hashlib.sha256()
        for x in (ids, table, other):
            digest.update(x.view(torch.int16).numpy())
        hashes[key] = digest.hexdigest()
        if op not in tables:
            tables[op] = table.to(device)
        args = (ids.to(device), tables[op], other.to(device))
        print(key, hashes[key], [x.data_ptr() for x in args])
        for impl, pair in ops.items():
            call = pair[op]
            if mode in ("p", "v"):
                call(*args)
                backend.synchronize()
                return
            if mode == "check":
                scratch.neg_()
                cold = call(*args)
                hot = call(*args)
                assert hot.shape == (t, K if op == "p" else 768)
                assert hot.dtype == torch.bfloat16
                cold, hot = cold.cpu(), hot.cpu()
                assert torch.isfinite(hot).all() and torch.equal(cold, hot), (impl, key)
                outputs[impl, key] = hot
                continue
            for state in ("hot", "cold"):
                backend.synchronize()
                if device == "cuda":
                    torch.cuda.nvtx.range_push(f"{key}_{state}")
                else:
                    marker.abs()
                for _ in range(WARMUP + SAMPLES):
                    if state == "cold":
                        scratch.neg_()
                    call(*args)
                if device == "cuda":
                    backend.synchronize()
                    torch.cuda.nvtx.range_pop()
                else:
                    marker.abs()
                backend.synchronize()
    if mode == "check":
        torch.save(outputs, out / "outputs.pt")
    (out / f"{mode}.json").write_text(json.dumps(hashes, indent=2))
    print("PASS", device, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cuda", "npu"])
    parser.add_argument("mode", choices=["check", "time", "p", "v"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.device, args.mode, args.out)

"""Profile the single-head shared-query router only, from normalized X to IDs and scores."""
import argparse
import ast
import hashlib
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

SIZES = (1, 32, 256, 512, 1024, 2048, 4096, 8192)
BF = torch.bfloat16


def make_fixture():
    gen = torch.Generator().manual_seed(2026)

    def normal(*shape):
        return (torch.randn(*shape, generator=gen) / 192**0.5).to(BF)

    weight = normal(384, 768)
    keys = normal(1, 2, 1138, 192, 2)
    cores = torch.rand(2, 1, 2, 2, generator=gen).to(BF)
    u, _, v = torch.svd(cores.sum(0).float())
    uv = torch.stack([z[0, :, 0] for z in (u, v)], -1).to(BF)
    shuffle = torch.randperm(1138**2, generator=gen)
    inputs = {t: F.layer_norm(torch.randn(t, 768, generator=gen), (768,)).to(BF)
              for t in SIZES}
    return dict(weight=weight, keys=keys, cores=cores, uv=uv, shuffle=shuffle, inputs=inputs)


def retrieval(npu):
    """Use repository retrieval code without importing training or CUDA extensions."""
    import einops
    path = Path(__file__).resolve().parents[2] / "olmo/ultramem_layer_v2.py"
    tree = ast.parse(path.read_text())
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
    method, = [m for m in classes["UltraMemLayerV2"].body
               if getattr(m, "name", "") == "TuckerDecomposedQueryKeyRetrieval"]
    module = ast.Module(body=[classes["ParallelKeyQueryInnerProduct"], method], type_ignores=[])
    namespace = dict(torch=torch, einops=einops, partial=partial, USE_NPU=npu)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[method.name]


class Workload:
    def __init__(self, fixture, device, native, *, fused=False):
        self.npu = device == "npu"
        self.weight, self.keys, self.cores, self.uv, self.shuffle = (
            fixture[name].to(device) for name in ("weight", "keys", "cores", "uv", "shuffle"))
        self.scale = torch.full((192,), 192**(-0.4), dtype=BF, device=device)
        self.bias = torch.zeros_like(self.scale)
        self.inputs = {t: x.to(device) for t, x in fixture["inputs"].items()}
        self.native = None
        self.fused = fused
        if native:
            from ascendc_ops.router import Router
            self.native = Router(self.normalized_keys()[0], self.uv, self.cores[:, 0], self.shuffle, 32)
        else:
            self.retrieve = retrieval(self.npu)
            self.layer = SimpleNamespace(
                knn=32, tucker_multihead=2, key_balance_reg_coef=0,
                tucker_core_u=self.uv[:, 0].contiguous().view(1, 1, 1, 2),
                tucker_core_v=self.uv[:, 1].contiguous().view(1, 1, 1, 2),
                tucker_core_uv=self.uv, tucker_core=tuple(self.cores.unbind()),
                tucker_core_stacked=self.cores)

    def norm(self, x):
        return F.layer_norm(x, (192,), self.scale, self.bias, 1e-5)

    def normalized_keys(self):
        return self.norm(self.keys.transpose(3, 4)).transpose(3, 4)

    def query(self, x):
        return self.norm(F.linear(x, self.weight).view(len(x), 2, 1, 192))

    def __call__(self, x):
        q = self.query(x)
        if self.native is not None:
            query = q.squeeze(2)
            return self.native.fused(query) if self.fused else self.native(query)
        if not self.npu:
            # CUDA's inner product splits the last dimension into two full queries.
            q = q.view(len(x), 1, 384)
        scores, ids, _ = self.retrieve(self.layer, q, self.normalized_keys())
        if self.npu:
            ids = F.embedding(ids, self.shuffle.unsqueeze(1)).squeeze(-1)
        else:
            ids = self.shuffle[ids]
        return ids, scores


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("fixture", "npu", "cuda", "ascendc", "fused"))
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--check", type=Path, help="Save checked outputs instead of timing")
    parser.add_argument("--diag", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.backend == "fixture":
        torch.save(make_fixture(), args.fixture)
        return
    device = "cuda" if args.backend == "cuda" else "npu"
    if device == "npu":
        import torch_npu
        print(torch_npu.__version__)
    api = getattr(torch, device)
    api.set_device(0)
    print(torch.__version__, api.get_device_name(0), torch.version.cuda)
    digest = hashlib.sha256(args.fixture.read_bytes()).hexdigest()
    print("fixture", digest)
    fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
    router = Workload(fixture, device, args.backend in ("ascendc", "fused"),
                      fused=args.backend == "fused")
    scratch = torch.ones(256 * 1024**2, device=device, dtype=BF)
    marker = torch.ones(64, device=device)
    outputs = {}
    for t in SIZES:
        x = router.inputs[t]
        if args.diag:
            if t == 2048:
                router(x)
                api.synchronize()
                break
            continue
        if args.check:
            ids, scores = router(x)
            scratch.neg_()
            ids2, scores2 = router(x)
            ids, scores = ids.cpu(), scores.cpu()
            assert ids.shape == (t, 32) and ids.dtype == torch.int64
            assert scores.shape == (t, 32, 2) and scores.dtype == BF
            assert torch.isfinite(scores).all() and 0 <= ids.min() and ids.max() < 1138**2
            assert (ids.sort().values.diff(dim=-1) > 0).all()
            assert torch.equal(ids, ids2.cpu()) and torch.equal(scores, scores2.cpu())
            outputs[t] = (ids, scores)
            continue
        for cache in ("hot", "cold"):
            api.synchronize()
            if device == "cuda":
                api.nvtx.range_push(f"{t}_{cache}")
            else:
                marker.abs()
            for _ in range(15):
                if cache == "cold":
                    scratch.neg_()
                router(x)
            if device == "cuda":
                api.synchronize()
                api.nvtx.range_pop()
            else:
                marker.abs()
            api.synchronize()
    if args.check:
        torch.save((digest, outputs), args.check)
    print("PASS", args.backend)


if __name__ == "__main__":
    run()

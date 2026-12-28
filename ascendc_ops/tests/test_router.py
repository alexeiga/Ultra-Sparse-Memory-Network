"""Run on an A5 NPU after building ascendc_ops.router."""
import argparse
import unittest
from pathlib import Path

import torch

from ascendc_ops.router import Router


def check_winners(op, q, keys, uv, cores, shuffle, *, device_reference=False):
    """Accept different IDs only when their scores are tied at a Top-K boundary."""
    t, k = len(q), op.k
    packed = op.axes(q)
    ids, scores = op._pairs(packed)
    fused_ids, fused_scores = op.fused(q)
    assert torch.equal(fused_ids.cpu(), ids.cpu())
    assert torch.equal(fused_scores.cpu(), scores.cpu())
    ids, scores, data = ids.cpu(), scores.cpu(), packed.cpu()
    chosen = data >> 32
    selected = data.view(torch.bfloat16).reshape(2, t, k, 4)[..., :2]
    assert 0 <= chosen.min() and chosen.max() < op.n
    assert (chosen.sort().values.diff(dim=-1) > 0).all()
    assert 0 <= ids.min() and ids.max() < op.n**2
    assert (ids.sort().values.diff(dim=-1) > 0).all()

    if device_reference:
        # Match the original model's contraction order on the full BF16 fixture.
        query, key = q.unsqueeze(2), keys.unsqueeze(0)
        ref = torch.einsum("tahd,handr->thnra", query, key)
        ranks = torch.einsum("tahd,handr,ra->athn", query, key, uv).squeeze(2)
        dots = ref[:, 0].permute(3, 0, 1, 2).cpu()
    else:
        dots = torch.einsum("tad,andr->atnr", q.cpu().float(), keys.float()).bfloat16()
        ranks = (dots.float() * uv.T[:, None, None, :].float()).sum(-1).bfloat16()
    values, reference_ids = ranks.topk(k)
    assert torch.equal(ranks.cpu().gather(2, chosen), values.cpu())
    expected = dots.gather(2, chosen[..., None].expand(-1, -1, -1, 2))
    assert torch.equal(selected, expected)

    if device_reference:
        assert torch.equal(chosen.sort().values, reference_ids.cpu().sort().values)
        left, right = selected.to(q.device).unbind()
        pair = torch.einsum("thir,chrs,thjs->cthij", left[:, None], cores[:, None], right[:, None])
        pair = pair.reshape(2, t, k*k).permute(1, 2, 0).cpu()
    else:
        left, right = selected.float().unbind()
        pair = torch.stack([((left @ c.float()).bfloat16().float() @ right.transpose(1, 2)).bfloat16()
                            for c in cores], -1).flatten(1, 2)

    def position(axis, coord):
        matches = chosen[axis, :, None, :] == coord[:, :, None]
        assert matches.any(-1).all()
        return matches.int().argmax(-1)

    logical = shuffle.cpu().argsort()[ids]
    index = position(0, logical // op.n) * k + position(1, logical % op.n)
    assert torch.equal(scores, pair.gather(1, index[..., None].expand(-1, -1, 2)))
    assert torch.equal(scores.sum(-1), pair.sum(-1).topk(k).values)
    return ids, scores


@torch.inference_mode()
def test_router():
    try:
        import torch_npu  # Register the NPU backend.
    except ImportError:
        raise unittest.SkipTest("Requires torch_npu")
    if not torch.npu.is_available():
        raise unittest.SkipTest("Requires an Ascend device")

    gen = torch.Generator().manual_seed(41)

    def rand(*dims):
        return torch.randint(-2, 3, dims, generator=gen).bfloat16()

    for k in range(1, 33):
        t = 465 if k == 32 else 1 + k % 19
        n = (1536, 97, 513, 1138)[k % 4]
        d = (192, 16, 512, 272)[k % 4]
        q, keys = rand(t, 2, d), rand(2, n, d, 2)
        q[0].zero_()  # All ties, including the single-token case.
        uv, cores = rand(2, 2), rand(2, 2, 2)
        shuffle = torch.randperm(n*n, generator=gen)
        op = Router(keys.npu(), uv.npu(), cores.npu(), shuffle.npu(), k)
        check_winners(op, q.npu(), keys, uv, cores, shuffle)
        assert op(q[:0].npu())[0].shape == (0, k)
        assert op.fused(q[:0].npu())[0].shape == (0, k)
    print("PASS K=1..32")


@torch.inference_mode()
def audit(path):
    from ascendc_ops.benchmarks.benchmark_router import Workload

    fixture = torch.load(path, weights_only=True, map_location="cpu")
    native = Workload(fixture, "npu", True)
    baseline = Workload(fixture, "npu", False)
    keys = native.normalized_keys()[0]
    for t, x in native.inputs.items():
        ids, scores = check_winners(native.native, native.query(x).squeeze(2), keys, native.uv,
                                    native.cores[:, 0], native.shuffle, device_reference=True)
        ref_ids, ref_scores = baseline(x)
        assert torch.equal(scores.sum(-1), ref_scores.cpu().sum(-1))
        changed = (ids.sort().values != ref_ids.cpu().sort().values).any(-1)
        print("PASS", t, "tokens, different tied sets", int(changed.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    test_router()
    if args.fixture:
        audit(args.fixture)

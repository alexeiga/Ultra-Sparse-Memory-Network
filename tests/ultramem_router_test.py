"""Check both UltraMemV2 router paths against explicit per-rank dot products."""
from types import SimpleNamespace

import pytest
import torch

from olmo import ultramem_layer_v2 as router


def reference(query, keys, u, v, cores, topk):
    shortlist = []
    for axis, factor in enumerate((u, v)):
        dots = []
        for rank in range(keys.size(-1)):
            q = query[:, axis, rank if query.size(2) > 1 else 0]
            k = keys[:, axis, :, :, rank]
            dots.append((q[:, None, None, :] * k[None]).sum(-1))
        refined = torch.stack(dots, dim=-1)
        ids = (refined * factor).sum(-1).topk(topk).indices
        shortlist.append((ids, refined.gather(2, ids[..., None].expand(-1, -1, -1, keys.size(-1)))))

    (rows, left), (cols, right) = shortlist
    ids = rows[..., :, None] * keys.size(2) + cols[..., None, :]
    scores = torch.stack([left @ core @ right.transpose(-1, -2) for core in cores], dim=-1)
    scores = scores.flatten(2, 3)
    best = scores.sum(-1).topk(topk).indices
    selected = scores.gather(2, best[..., None].expand(-1, -1, -1, len(cores)))
    return selected.flatten(1, 2), ids.flatten(2).gather(2, best).flatten(1)


@pytest.mark.parametrize("npu", [False, True])
@pytest.mark.parametrize("query_ranks", [1, 2])
@pytest.mark.parametrize("heads", [1, 2])
def test_router_rank_selection(monkeypatch, npu, query_ranks, heads):
    monkeypatch.setattr(router, "USE_NPU", npu)
    generator = torch.Generator().manual_seed(340)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64, requires_grad=True)

    query = rand(3, 2, query_ranks, 8)
    keys = rand(heads, 2, 11, 8, 2)
    u, v = rand(1, heads, 1, 2), rand(1, heads, 1, 2)
    cores = rand(2, heads, 2, 2)
    layer = SimpleNamespace(
        knn=4, key_balance_reg_coef=0, tucker_multihead=2,
        tucker_core_u=u, tucker_core_v=v, tucker_core=cores, tucker_core_stacked=cores,
    )
    expected, expected_ids = reference(query, keys, u, v, cores, layer.knn)
    scores, ids, _ = router.UltraMemLayerV2.TuckerDecomposedQueryKeyRetrieval(layer, query, keys)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(scores, expected)
    inputs = (query, keys, cores)
    grads = torch.autograd.grad(scores.sum(), inputs)
    torch.testing.assert_close(grads, torch.autograd.grad(expected.sum(), inputs))
    assert (grads[0].abs().sum(-1) > 0).all()

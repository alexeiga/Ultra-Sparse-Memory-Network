"""Compare saved BF16 results from both Ascend paths with the original CUDA output."""
import argparse
import json
from pathlib import Path

import torch

from ascendc_ops.benchmarks.benchmark import SIZES


def compare(a5, l20):
    torch.set_num_threads(2)
    reference = torch.load(l20 / "outputs.pt", map_location="cpu", weights_only=True)
    actual = torch.load(a5 / "outputs.pt", map_location="cpu", weights_only=True)
    hashes = json.loads((l20 / "check.json").read_text())
    assert hashes == json.loads((a5 / "check.json").read_text())
    assert set(hashes) == {f"{op}_{t}" for op in "pv" for t in SIZES}
    rows = []
    for op in "pv":
        for impl in ("PyTorch", "Ascend C"):
            worst, relative, equal, count = 0., 0., 0, 0
            for t in SIZES:
                key = f"{op}_{t}"
                ref, got = reference["L20", key], actual[impl, key]
                assert ref.dtype == got.dtype == torch.bfloat16
                assert torch.isfinite(ref).all() and torch.isfinite(got).all()
                torch.testing.assert_close(got, ref, rtol=0.016, atol=0.016)
                error = got.double() - ref.double()
                worst = max(worst, error.abs().max().item())
                relative = max(relative, (error.norm() / ref.double().norm().clamp_min(1e-30)).item())
                equal += (got == ref).sum().item()
                count += got.numel()
            rows.append((op.upper(), impl, worst, relative, equal, count))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a5", type=Path)
    parser.add_argument("l20", type=Path)
    args = parser.parse_args()
    for row in compare(args.a5, args.l20):
        print(*row)

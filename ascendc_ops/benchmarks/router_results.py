"""Read msprof and Nsight Systems exports and print the full-router tables."""
import argparse
import csv
import sqlite3
import statistics
from pathlib import Path

import torch

from .benchmark_router import SIZES


def durations(items, cold):
    width, remainder = divmod(len(items), 15)
    assert width and not remainder
    signature = [name for name, _ in items[:width]]
    if cold:
        assert "neg" in signature[0].lower()
    assert not any("neg" in n.lower() for n in signature[int(cold):])
    for i in range(15):
        calls = items[i*width:(i+1)*width]
        assert [n for n, _ in calls] == signature
        yield sum(us for _, us in calls[int(cold):])


def npu_times(root, backend):
    path, = (root / backend).rglob("task_time*.csv")
    with path.open() as f:
        tasks = [(r["kernel_name"], float(r["task_time(us)"])) for r in csv.DictReader(f)
                 if r["kernel_name"] != "N/A"]
    markers = [i for i, (name, _) in enumerate(tasks) if name.startswith("Abs_")]
    assert len(markers) == 4 * len(SIZES)
    for j, tokens in enumerate(SIZES):
        for c, cache in enumerate(("hot", "cold")):
            i = 4*j + 2*c
            items = tasks[markers[i]+1:markers[i+1]]
            if backend in ("ascendc", "fused"):
                assert "MatMul" in items[c][0] and "LayerNorm" in items[c+1][0]
            if backend == "fused":
                assert len(items) == (3+c)*15 and "router_fused" in items[-1][0]
            elif backend == "ascendc":
                assert len(items) == (4+c)*15
                assert "router_axes" in items[-2][0] and "router_pairs" in items[-1][0]
            else:
                assert sum(name.startswith("TopK") for name, _ in items) == 45
            yield (tokens, cache, backend), list(durations(items, c))


def gpu_times(root):
    db = sqlite3.connect((root / "time.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for t in SIZES:
            for c, cache in enumerate(("hot", "cold")):
                (start, end), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?",
                                           (f"{t}_{cache}",))
                items = list(db.execute("""
                    SELECT s.value, (k.end-k.start)/1000.0
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
                    WHERE k.start>=? AND k.end<=? ORDER BY k.start
                """, (start, end)))
                yield (t, cache, "cuda"), list(durations(items, c))
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a5", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    outputs = {}
    hashes = set()
    times = dict(gpu_times(args.gpu))
    for backend in ("cuda", "ascendc", "fused", "npu"):
        root = args.gpu if backend == "cuda" else args.a5
        digest, outputs[backend] = torch.load(root / f"{backend}.pt", weights_only=True,
                                              map_location="cpu")
        hashes.add(digest)
        if backend != "cuda":
            times.update(npu_times(root, backend))
    assert len(hashes) == 1
    if args.samples:
        with args.samples.open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["tokens", "cache", "backend", "iteration", "us"])
            for key, samples in times.items():
                for i, us in enumerate(samples, -5):
                    writer.writerow([*key, i, us])

    for t in SIZES:
        for split, fused in zip(outputs["ascendc"][t], outputs["fused"][t]):
            assert torch.equal(split, fused), f"Split and fused outputs differ for {t} tokens"

    for cache in ("hot", "cold"):
        print(f"## {cache.title()} cache\n")
        print("| Tokens | A5 PyTorch | A5 split | A5 fused | L20 PyTorch | "
              "A5 PyTorch / split | A5 PyTorch / fused | L20 / split | L20 / fused |")
        print("|---:|" + "---:|" * 8)
        for t in SIZES:
            p, s, f, g = [statistics.median(times[t, cache, b][5:])
                          for b in ("npu", "ascendc", "fused", "cuda")]
            print(f"| {t:,} | {p:,.2f} | {s:,.2f} | {f:,.2f} | {g:,.2f} | "
                  f"{p/s:.2f}× | {p/f:.2f}× | {g/s:.2f}× | {g/f:.2f}× |")
        print()

    print("## Accuracy\n")
    print("Split and fused returned identical ordered IDs and BF16 scores at every size. "
          "Both are compared with each PyTorch backend below. Overlap ignores ID order. "
          "Maximum absolute error covers both BF16 channels for shared IDs only.\n")
    print("| Tokens | A5 overlap | A5 max error | L20 overlap | L20 max error |")
    print("|---:|---:|---:|---:|---:|")
    for t in SIZES:
        ids, scores = outputs["ascendc"][t]
        row = [f"{t:,}"]
        for b in ("npu", "cuda"):
            ref, values = outputs[b][t]
            matches = ids[:, :, None] == ref[:, None, :]
            shared = matches.any(-1)
            aligned = values.gather(1, matches.int().argmax(-1)[..., None].expand(-1, -1, 2))
            error = (scores.float() - aligned.float()).abs()[shared].max().item()
            if b == "npu":
                assert error == 0 and torch.equal(scores.sum(-1), values.sum(-1))
            row.extend([f"{shared.double().mean():.4%}", f"{error:.5g}"])
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()

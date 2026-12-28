"""Check profile structure and generate the six P/V benchmark tables."""
import argparse
import csv
import json
import sqlite3
from pathlib import Path
from statistics import median

from ascendc_ops.benchmarks.benchmark import SAMPLES, SIZES, WARMUP
from ascendc_ops.tests.accuracy import compare


def cases():
    for t in SIZES:
        for op in "pv":
            for cache in ("hot", "cold"):
                yield op, t, cache


def samples(steps, op, impl, cache):
    """Verify each repeat has the same kernel sequence, excluding the cold primer."""
    width, rem = divmod(len(steps), WARMUP + SAMPLES)
    assert not rem and width > 0
    signature = [name for name, _ in steps[:width]]
    start = int(cache == "cold")
    if start:
        assert "neg" in signature[0].lower(), signature
    kernels = signature[start:]
    assert not any("neg" in name.lower() for name in kernels)
    if impl == "L20":
        target = "glu_forward_v4_kernel" if op == "p" else "lookup_reduce_forward_wmma_kernel"
        assert len(kernels) == 1 and target in kernels[0], kernels
    elif impl == "Ascend C":
        assert kernels == [f"um_{op}_case_d_0"], kernels
    else:
        assert any("Embedding" in n for n in kernels) and any("MatMul" in n for n in kernels), kernels
    times = []
    for pos in range(0, len(steps), width):
        group = steps[pos:pos + width]
        assert [name for name, _ in group] == signature
        times.append(sum(duration for _, duration in group[start:]))
    return times


def ascend(root):
    path, = (root / "tasks").rglob("task_time*.csv")
    with path.open() as fp:
        rows = list(csv.DictReader(fp))
    assert len({r["stream_id"] for r in rows}) == 1
    steps = [(r["kernel_name"], float(r["task_time(us)"])) for r in rows]
    marks = [j for j, (name, _) in enumerate(steps) if name.startswith("Abs_")]
    assert len(marks) == len(SIZES) * 2 * 2 * 2 * 2, len(marks)
    bounds = iter(marks)
    for t in SIZES:
        for op in "pv":
            for impl in ("Ascend C", "PyTorch"):
                for cache in ("hot", "cold"):
                    a, b = next(bounds), next(bounds)
                    yield (op, t, cache, impl), samples(steps[a + 1:b], op, impl, cache)


def cuda(root):
    db = sqlite3.connect((root / "um.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for op, t, cache in cases():
            (a, b), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (f"{op}_{t}_{cache}",))
            steps = list(db.execute(
                "SELECT s.value,(k.end-k.start)/1000.0 FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN StringIds s ON s.id=k.demangledName WHERE k.start>=? AND k.end<=? ORDER BY k.start",
                (a, b),
            ))
            yield (op, t, cache, "L20"), samples(steps, op, "L20", cache)
    finally:
        db.close()


def results(a5, l20):
    accuracy = compare(a5, l20)
    for root in (a5, l20):
        assert json.loads((root / "time.json").read_text()) == json.loads((root / "check.json").read_text())
    runs = dict(ascend(a5))
    runs.update(cuda(l20))
    assert len(runs) == len(SIZES) * 12
    return accuracy, runs


def report(accuracy, runs):
    lines = [
        "# UltraMemV2 P and V performance",
        "",
        "One shard of the four-way configuration, BF16, top-32, P64 and V192. "
        "All three implementations used identical inputs verified by SHA-256. "
        "See the [tested environment and commands](README.md#benchmarks).",
        "",
        "## Combined P + V performance",
        "",
        "Times in µs are sums of the separately measured P and V medians. "
        "They exclude routing, communication, gating and host overhead. "
        "Both ratios divide by Ascend C time. A value above 1× means Ascend C was faster.",
    ]

    def table(ops, cache):
        rows = [
            "",
            "| Tokens | A5 PyTorch | A5 Ascend C | L20 CUDA | A5 PyTorch / AscendC | L20 / AscendC |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for t in SIZES:
            pt, ac, gpu = (
                sum(median(runs[op, t, cache, name][WARMUP:]) for op in ops)
                for name in ("PyTorch", "Ascend C", "L20")
            )
            rows.append(f"| {t:,} | {pt:.2f} | **{ac:.2f}** | {gpu:.2f} | {pt/ac:.2f}× | {gpu/ac:.2f}× |")
        return rows

    for cache in ("hot", "cold"):
        lines += ["", f"### {cache.capitalize()} cache", *table("pv", cache)]

    lines += [
        "",
        "## Individual kernel performance",
        "",
        "Each median uses ten measurements after five warmups. A5 PyTorch sums active "
        "device tasks per call. Ascend C and L20 each run one fused kernel per operation. "
        "Hot calls reuse the same inputs. Cold calls follow an untimed 512 MiB scratch "
        "negation, which applies cache pressure without guaranteeing full eviction.",
    ]
    for op in "pv":
        for cache in ("hot", "cold"):
            lines += [
                "", "<details>", f"<summary>{op.upper()} — {cache} cache</summary>",
                *table(op, cache), "", "</details>",
            ]

    lines += [
        "",
        "## Accuracy",
        "",
        "The baseline for both A5 implementations is **the original fused CUDA kernels on NVIDIA L20**. "
        "Maximum absolute error and relative L2 are the worst values across eight sizes. "
        "Exact agreement counts equal BF16 elements across all sizes. "
        "Every case passed with absolute and relative tolerances of 0.016. "
        "Hot and cold outputs matched exactly within each implementation.",
        "",
        "| Op | A5 implementation | Max absolute error | Relative L2 | Exact agreement |",
        "|---|---|---:|---:|---:|",
    ]
    for op, impl, worst, rel, equal, count in accuracy:
        lines.append(f"| {op} | {impl} | {worst:.6g} | {rel:.3g} | {100 * equal / count:.6f}% |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a5", type=Path)
    parser.add_argument("l20", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "performance.md")
    args = parser.parse_args()
    args.output.write_text(report(*results(args.a5, args.l20)), encoding="utf-8")

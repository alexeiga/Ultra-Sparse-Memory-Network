"""Load only the two upstream CUDA extensions needed for this comparison."""
from pathlib import Path

from torch.utils.cpp_extension import load


def extensions():
    root = Path(__file__).resolve().parents[2] / "fuse_ops"
    return {
        op: load(
            name,
            [str(root / (name + suffix)) for suffix in (".cpp", ".cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-gencode", "arch=compute_80,code=sm_80", "--use_fast_math"],
        )
        for op, name in (("p", "fused_glu"), ("v", "fused_lookup"))
    }


if __name__ == "__main__":
    extensions()

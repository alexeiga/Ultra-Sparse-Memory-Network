"""Compile shape-specific libraries in a fresh directory for each toolchain."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from .shapes import PROFILES

ROOT = Path(__file__).resolve().parent


def build(backend, cfg):
    name = f"pv_{backend}_{cfg.d}"
    out = ROOT / "build" / cfg.tag / backend
    out.mkdir(parents=True, exist_ok=False)
    if backend == "cuda":
        source = ROOT / "cuda/kernel.cu"
        flags = [f"-D{k}={v}" for k,v in cfg.defines.items()]
        commands = [["nvcc", "-std=c++17", "-arch=sm_89", "-O3", "--use_fast_math",
                     "-c", "-Xcompiler=-fPIC", "-Xptxas=-v", *flags,
                     str(source), "-o", "pv.o"],
                    ["g++", "-shared", "pv.o", "-L"+str(Path(shutil.which("nvcc")).resolve().parents[1] / "lib64"), "-lcudart_static", "-ldl", "-lpthread", "-lrt", "-o", "libpv.so"]]
    else:
        defines = "".join(f"#define {k} {v}\n" for k,v in cfg.defines.items())
        source = ROOT / f"ascendc/{backend}.cpp"
        (out / "kernel.cpp").write_text(f"#define ENTRY {name}\n"+defines+source.read_text())
        shutil.copyfile(ROOT / "ascendc/CMakeLists.txt", out / "CMakeLists.txt")
        commands = [["cmake", "-S", ".", "-B", "cmake", "-DCMAKE_BUILD_TYPE=Release"],
                    ["cmake", "--build", "cmake", "-j2"]]
    with (out / "compile.log").open("w") as log:
        for cmd in commands:
            subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    if backend != "cuda":
        shutil.copyfile(out / "cmake/lib/libpacked.so", out / "libpv.so")
    sha = hashlib.sha256((out / "libpv.so").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(dict(name=name, profile=cfg.tag, sha256=sha)))
    print(name, cfg.tag, sha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["npu", "cuda"])
    parser.add_argument("--width", type=int, choices=PROFILES, nargs="+", default=list(PROFILES))
    args = parser.parse_args()
    backends = ["cuda"] if args.target == "cuda" else ["aiv", "mix"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(build,b,PROFILES[d]) for d in args.width for b in backends]
        for job in jobs:
            job.result()

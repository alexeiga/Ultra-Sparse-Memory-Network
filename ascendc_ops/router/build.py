"""Build the split and fused inference kernels with the active CANN environment."""
import os
from pathlib import Path
import subprocess


def main():
    if not os.environ.get("ASCEND_HOME_PATH"):
        raise SystemExit("Source the CANN environment first")
    root = Path(__file__).resolve().parent
    build = root / "build"
    subprocess.run(["cmake", "-S", root, "-B", build, "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", build, "-j", "4"], check=True)


if __name__ == "__main__":
    main()

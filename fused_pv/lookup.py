"""Standalone single-device P + V. No model imports, device scans or implicit fallback."""
import ctypes as ct
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from .shapes import PROFILES, Shape


@lru_cache(None)
def _load(backend, cfg):
    folder = Path(__file__).resolve().parent / "build" / cfg.tag / backend
    binary = folder / "libpv.so"
    if not binary.is_file():
        raise FileNotFoundError(f"Missing {backend} build for {cfg.tag}")
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest["profile"] != cfg.tag or manifest["name"] != f"pv_{backend}_{cfg.d}"
            or manifest["sha256"] != hashlib.sha256(binary.read_bytes()).hexdigest()):
        raise RuntimeError(f"Invalid binary for {cfg.tag}")
    lib = ct.CDLL(str(binary))
    prefix = [] if backend == "cuda" else [ct.c_uint32]
    fn = getattr(lib, "launch_pv" if backend == "cuda" else "aclrtlaunch_" + manifest["name"])
    fn.argtypes = prefix + [ct.c_void_p]*7 + [ct.c_uint32]*2
    fn.restype = ct.c_int
    return fn


def fused_lookup(ids, p, v, query, scores, *, offset, backend, layer_rows=None, out=None):
    """Unsharded top-K lookup. Shuffled IDs must be in [0,layer_rows); no sentinels."""
    if backend not in ("cuda", "aiv", "mix"):
        raise ValueError("Select cuda, aiv or mix")
    if ids.ndim != 2 or p.ndim != 2:
        raise ValueError("Expected matrices of IDs and P values")
    t, k = ids.shape
    n, d = p.shape
    if layer_rows is None:
        if d not in PROFILES or PROFILES[d].rows != n:
            raise ValueError("Specify layer_rows for a custom table")
        layer_rows = PROFILES[d].layer_rows
    cfg = Shape(k, d, n, layer_rows)
    if not isinstance(offset, int) or not 0 <= offset < n or t*d >= 2**31:
        raise ValueError("Invalid layer offset or token count")
    if v.shape != (n,d) or query.shape != (t,d) or scores.shape != (t,k,2):
        raise ValueError("Expected matching P/V widths, query [T,D] and two scores [T,K,2]")
    if out is None:
        out = query.new_empty((t,d))
    if out.shape != (t,d):
        raise ValueError("Expected output [T,D]")
    args = (ids,p,v,query,scores,out)
    if ids.dtype != torch.int64 or any(x.dtype != torch.bfloat16 for x in args[1:]):
        raise TypeError("Expected INT64 IDs and BF16 tensors")
    dev = "cuda" if backend == "cuda" else "npu"
    if ids.device.type != dev or any(x.device != ids.device for x in args):
        raise ValueError(f"All inputs must be on one {dev} device")
    if any(not x.is_contiguous() or x.data_ptr() % 16 for x in args):
        raise ValueError("Expected 16-byte aligned contiguous tensors")
    if torch.is_grad_enabled() and any(x.requires_grad for x in args):
        raise RuntimeError("Forward inference only")
    if not t:
        return out
    if any(out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in args[:-1]):
        raise ValueError("Output storage must be independent of the inputs")
    if dev == "npu" and os.getenv("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before importing torch_npu")
    api = getattr(torch,dev)
    with api.device(ids.device):
        fn = _load(backend, cfg)
        stream = api.current_stream()
        launch = (stream.cuda_stream,) if dev == "cuda" else (56 if backend=="aiv" else 28, stream.npu_stream)
        rc = fn(*launch, *[x.data_ptr() for x in args], t, offset)
        if rc:
            raise RuntimeError(f"{backend} kernel launch failed with code {rc}")
        for x in args:
            x.record_stream(stream)
    return out

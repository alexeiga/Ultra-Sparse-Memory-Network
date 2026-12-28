"""Standalone shared-query, rank-two router for A5. All weights are inference snapshots."""
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _load(name):
    lib = ct.CDLL(str(Path(__file__).resolve().parent / f"build/lib/lib{name}.so"))
    fn = getattr(lib, "aclrtlaunch_router_" + name)
    ptrs, dims = {"axes": (4, 4), "pairs": (5, 3), "fused": (7, 4)}[name]
    fn.argtypes = [ct.c_uint32] + [ct.c_void_p]*(ptrs+1) + [ct.c_uint32]*dims
    fn.restype = ct.c_int
    return fn


def _launch(name, tensors, dims):
    with torch.npu.device(tensors[0].device):
        stream = torch.npu.current_stream()
        rc = _load(name)(56 if name == "pairs" else 28, stream.npu_stream,
                         *(x.data_ptr() for x in tensors), *dims)
        if rc:
            raise RuntimeError(f"{name} launch returned {rc}")
        for x in tensors:
            x.record_stream(stream)


class Router:
    """Normalized keys [2,N,D,2], UV [rank,axis], cores [channel,rank,rank]."""

    def __init__(self, keys, uv, cores, shuffle, k):
        if os.getenv("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before starting Python")
        if keys.ndim != 4 or keys.shape[0] != 2 or keys.shape[-1] != 2:
            raise ValueError("Expected one head with two axes and two key ranks")
        _, n, d, _ = keys.shape
        if not (isinstance(k,int) and 1 <= k <= min(32,n) and n <= 1536
                and 16 <= d <= 512 and d%16 == 0):
            raise ValueError("Expected K in 1..min(32,N), N <= 1536, D in 16..512 in steps of 16")
        if uv.shape != (2,2) or cores.shape != (2,2,2) or shuffle.shape != (n*n,):
            raise ValueError("Expected uv [2,2], cores [2,2,2], shuffle [N*N]")
        self.device = keys.device
        if self.device.type != "npu" or any(t.device != self.device for t in (uv,cores,shuffle)):
            raise ValueError("Expected weights on one NPU")
        if any(t.dtype != torch.bfloat16 for t in (keys,uv,cores)) or shuffle.dtype != torch.int64:
            raise TypeError("Expected BF16 weights and INT64 shuffle")
        if any(t.requires_grad for t in (keys,uv,cores)):
            raise ValueError("Detach weights for inference")
        self.n, self.d, self.k = n, d, k
        self.keys = keys.new_zeros((2, (n+63)//64*64, 2, d))
        self.keys[:,:n].copy_(keys.transpose(-1,-2))
        self.uv = uv.T.clone(memory_format=torch.contiguous_format)
        self.cores = cores.clone(memory_format=torch.contiguous_format)
        self.shuffle = shuffle.clone(memory_format=torch.contiguous_format)

    def _validate_query(self, q):
        if q.ndim != 3 or q.shape[1:] != (2,self.d) or q.device != self.device:
            raise ValueError("Expected normalized Q [T,2,D] on router device")
        if q.dtype != torch.bfloat16 or not q.is_contiguous() or q.data_ptr()%32 or q.requires_grad:
            raise ValueError("Expected aligned, contiguous BF16 queries for inference")
        t = len(q)
        if t*2*self.d >= 2**32 or t*2*self.k >= 2**32:
            raise ValueError("Token count exceeds native indexing range")
        return t

    def axes(self, q):
        t = self._validate_query(q)
        packed = q.new_empty((2,t,self.k), dtype=torch.int64)
        if t:
            _launch("axes", (q,self.keys,self.uv,packed), (t,self.n,self.d,self.k))
        return packed

    def _pairs(self, packed):
        # Only consume the private packed records returned by axes().
        t = packed.size(1)
        ids = packed.new_empty((t,self.k))
        scores = packed.new_empty((t,self.k,2), dtype=torch.bfloat16)
        if t:
            _launch("pairs", (packed,self.cores,self.shuffle,ids,scores), (t,self.n,self.k))
        return ids, scores

    def fused(self, q):
        """Run both stages in one MIX launch, keeping the shortlists in UB."""
        t = self._validate_query(q)
        ids = q.new_empty((t, self.k), dtype=torch.int64)
        scores = q.new_empty((t, self.k, 2))
        if t:
            _launch("fused", (q, self.keys, self.uv, self.cores, self.shuffle, ids, scores),
                    (t, self.n, self.d, self.k))
        return ids, scores

    def __call__(self, q):
        return self._pairs(self.axes(q))

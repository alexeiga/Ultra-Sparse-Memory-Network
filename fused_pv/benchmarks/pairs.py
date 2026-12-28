"""Time 192-wide previous and current binaries on shared buffers in alternating order."""
from pathlib import Path
import sys

import torch

from .benchmark import control
from ..lookup import _load
from ..shapes import PROFILES
from ..tests.fixtures import fixtures


@torch.inference_mode()
def run(device, controls):
    torch.set_num_threads(4)
    if device == "npu":
        import torch_npu
        torch.npu.set_device(0)
    api = getattr(torch,device)
    cfg = PROFILES[192]
    marker = torch.ones(64, device=device)
    scratch = torch.ones(256*1024**2, device=device, dtype=torch.bfloat16)
    for key,off,args,digest in fixtures(cfg,device,False):
        out = torch.empty_like(args[3])
        t = len(out)
        for name in (["cuda"] if device=="cuda" else ["aiv","mix"]):
            previous = control(controls, name)
            fn = _load(name,cfg)
            stream = api.current_stream()
            prefix = (stream.cuda_stream,) if device=="cuda" else (56 if name=="aiv" else 28, stream.npu_stream)
            params = (*prefix, *[x.data_ptr() for x in args], out.data_ptr(), t, off)
            print("pair",key,digest,name,params)
            for state in ("hot","cold"):
                api.synchronize()
                if device=="cuda":
                    api.nvtx.range_push(f"pair:{t}:{name}:{state}")
                else:
                    marker.abs()
                for j in range(-5,10):
                    for old in ((True,False) if j%2==0 else (False,True)):
                        if state=="cold":
                            scratch.neg_()
                        if old:
                            previous(args,out,off)
                        else:
                            rc=fn(*params)
                            if rc:
                                raise RuntimeError((name,rc))
                if device=="cuda":
                    api.synchronize()
                    api.nvtx.range_pop()
                else:
                    marker.abs()
                api.synchronize()
    print("PASS pairs")


if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]))

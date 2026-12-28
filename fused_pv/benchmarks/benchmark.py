"""Run once for correctness and separately under Nsight Systems or msprof."""
import argparse
import ast
import ctypes as ct
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from ..lookup import fused_lookup
from ..shapes import PROFILES
from ..tests.fixtures import fixtures


def eager_method():
    # Exercise the exact upstream method without importing the training stack.
    path = Path(__file__).resolve().parents[2] / "olmo/ultramem_layer_v2.py"
    tree = ast.parse(path.read_text())
    method, = [m for cls in tree.body if getattr(cls, "name", "") == "UltraMemLayerV2"
               for m in cls.body if getattr(m, "name", "") == "ImplicitValueExpansion"]
    env = dict(torch=torch, USE_NPU=True)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), env)
    return env[method.name]


def control(path, op):
    """Optional frozen 192-wide launchers from the initial fusion experiments."""
    lib = ct.CDLL(str((path / f"{op}.so").resolve()))
    symbol = dict(cuda="launch_pv", aiv="aclrtlaunch_um_pair2", mix="aclrtlaunch_um_vcpipe")[op]
    fn = getattr(lib, symbol)
    fn.argtypes = [ct.c_uint32]*(2 if op=="cuda" else 1)+[ct.c_void_p]*7+[ct.c_uint32]*2
    fn.restype = ct.c_int

    def call(args, out, offset):
        if op == "cuda":
            prefix = (0, 16, torch.cuda.current_stream().cuda_stream)
        else:
            prefix = (56 if op=="aiv" else 28, torch.npu.current_stream().npu_stream)
        rc = fn(*prefix, *[x.data_ptr() for x in args], out.data_ptr(), len(out), offset)
        if rc:
            raise RuntimeError((op,rc))
        return out
    return call


@torch.inference_mode()
def run(device, mode, dest, controls=None):
    torch.set_num_threads(4)
    if device == "cuda":
        from ascendc_ops.benchmarks.cuda import extensions
        cuda = extensions()
        print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
        names = ["cuda"]
    else:
        import torch_npu
        torch.npu.set_device(0)
        print(torch.__version__,torch_npu.__version__,torch.npu.get_device_name(0))
        orig = eager_method()
        names = ["aiv","mix"]
    api = getattr(torch,device)
    dest.mkdir(exist_ok=True,parents=True)
    old = {n:control(controls,n) for n in names} if controls else {}
    marker = torch.ones(64,device=device)
    scratch = torch.ones(256*1024**2,device=device,dtype=torch.bfloat16)
    saved, hashes, labels = {}, {}, []
    for d,cfg in PROFILES.items():
        n,l = cfg.rows,cfg.layer_rows
        for case,offset,args,digest in fixtures(cfg, device, mode=="check"):
            key = f"{d}:{case}"
            hashes[key] = digest
            ids,p,v,q,s = args
            t = len(ids)
            print(key,digest,[x.data_ptr() for x in args])
            buf = q.new_empty(t+2,d)
            out = buf[1:-1]
            if device=="cuda":
                def reference():
                    pre = cuda["p"].forward(ids.int(),p,q,n,l,offset,1,0,False)
                    scores = (pre.unsqueeze(-1)*s).permute(2,0,1).contiguous()
                    return cuda["v"].forward(ids.int(),v,scores,n,l,offset,1,0,False)
            else:
                layer = SimpleNamespace(knn=cfg.k,head=1,tucker_multihead=2,value_expand_time=1,
                                        pre_values_for_look_up=p,values_for_look_up=v)
                def reference():
                    return orig(layer,s,ids,q,n,l,offset)
            paths = {"original":reference}
            for op in names:
                if d == 192 and controls:
                    paths["old_"+op] = lambda name=op:old[name](args,out,offset)
                paths[op] = lambda name=op:fused_lookup(*args,offset=offset,backend=name,out=out)
            for name,fn in paths.items():
                if mode=="check":
                    buf.fill_(-777)
                    out.fill_(float("nan"))
                    api.synchronize()
                    got = fn().cpu()
                    assert got.shape == (t,d) and got.dtype == torch.bfloat16
                    assert torch.isfinite(got).all()
                    assert (buf[0].cpu()==-777).all() and (buf[-1].cpu()==-777).all()
                    if case.endswith("_zero"): assert not got.count_nonzero()
                    if case.endswith("_half"): assert not got[:,:d//2].count_nonzero()
                    if case.endswith("_edge"): assert not got[:10,d//2:].count_nonzero()
                    saved[key,name] = got
                    torch.testing.assert_close(got,saved[key,"original"],atol=.016,rtol=.016)
                    if (key,"old_"+name) in saved:
                        assert torch.equal(got,saved[key,"old_"+name])
                    continue
                for state in ("hot","cold"):
                    label = f"pv:{d}:{t}:{name}:{state}"
                    labels.append(label)
                    api.synchronize()
                    if device=="cuda":
                        api.nvtx.range_push(label)
                    else:
                        marker.abs()
                    for _ in range(15):
                        if state=="cold":
                            scratch.neg_()
                        fn()
                    if device=="cuda":
                        api.synchronize()
                        api.nvtx.range_pop()
                    else:
                        marker.abs()
                    api.synchronize()
    if mode=="check":
        torch.save(saved, dest/"outputs.pt")
    (dest/f"{mode}.json").write_text(json.dumps(dict(hashes=hashes,labels=labels),indent=2))
    print("PASS",mode)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device",choices=["npu","cuda"])
    parser.add_argument("mode",choices=["check","time"])
    parser.add_argument("dest",type=Path)
    parser.add_argument("--controls",type=Path)
    run(**vars(parser.parse_args()))

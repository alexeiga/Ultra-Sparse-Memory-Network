"""Exercise all 8,192 logical top-k/width combinations through native D."""
from pathlib import Path
import sys
import json
import torch,torch_npu
from ascendc_ops import lookup
from ascendc_ops.tiling import GRID,shape
torch.set_num_threads(2)
torch.npu.set_device(0)
torch.manual_seed(4242)

def forbidden(*args):
    raise AssertionError('Unexpected fallback while testing D')

lookup._fallback=forbidden
results=[]
with torch.inference_mode():
    for spec in GRID:
        op,k,d=spec.split(':')
        if len(sys.argv)>1 and op!=sys.argv[1]:continue
        k,d=int(k),int(d)
        cfg=shape(op,k,d)
        assert lookup._load(op,k,d) is not None,spec
        fn=lookup.gate if op=='p' else lookup.values
        # Include nonzero offsets and duplicate IDs. All sums are exact BF16 integers.
        layer=256
        w=torch.randint(-1,2,(701,d),dtype=torch.int32).to(torch.bfloat16)
        dev=w.npu()
        for logical in range(k-15,k+1):
            t=229 if logical==k else (logical%4+1)
            ids=torch.randint(0,4*layer,(t,logical),dtype=torch.int32)
            ids[:,0]=0
            if logical>1:ids[:,-1]=4*layer-1
            x=torch.randint(-1,2,(t,d if op=='p' else logical),dtype=torch.int32).to(torch.bfloat16)
            v=w[ids.long()%layer+401].float()
            if op=='p':
                ref=(v*x.float()[:,None,:]).sum(-1).bfloat16()
            else:
                ref=torch.zeros(t,4,d).scatter_add_(1,(ids.long()//layer).unsqueeze(-1).expand_as(v),v*x.float()[:,:,None]).flatten(1).bfloat16()
            got=fn(ids.npu(),dev,x.npu(),layer_rows=layer,offset=401).cpu()
            assert got.is_contiguous() and got.shape==ref.shape and got.dtype==ref.dtype
            assert torch.equal(got,ref),(spec,logical,t,(got.float()-ref.float()).abs().max())
        print('PASS',op,k,d,cfg['tile'],k-15,k,flush=True)
        results.append(spec)
print('TOTAL',len(results),'native builds',len(results)*16,'logical cases')

"""Compare the standalone kernels to the original PyTorch helpers at matching digests."""
import hashlib
from pathlib import Path
import sys
import torch
import torch_npu
from ascendc_ops.lookup import gate, values, _load

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'olmo'))
from pytorch_kernels import pytorch_xperf_glu, pytorch_fused_lookup

torch.set_num_threads(2)
torch.npu.set_device(0)
for op, width in [('p', 64), ('v', 192)]:
    if _load(op, 32, width) is None:
        raise RuntimeError(f'Missing native {op} build. Run python ascendc_ops/build.py p:32:64 v:32:192 first.')
torch.manual_seed(42)
N,L,K=262144,16384,32
bf=torch.bfloat16
def rand(*shape):return torch.randn(*shape).to(bf)
P,V=rand(N,64),rand(N,192)
p,v=P.npu(),V.npu()


def run_case(op,ids,table,other,offset,pad):
    i,w=ids.npu(),other.npu()
    if op=='p':
        want=pytorch_xperf_glu(i,table,w,N,L,offset,1,pad if pad is not None else 0,pad is not None)
        fn=gate
    else:
        want=pytorch_fused_lookup(i,table,w,pad if pad is not None else N,N,L,offset,4,True)
        fn=values
    got=fn(i,table,w,layer_rows=L,offset=offset,padding_idx=pad)
    torch.testing.assert_close(got.cpu(),want.cpu(),rtol=.016,atol=.016)
    print('MATCH',op,tuple(ids.shape),offset,pad,(got.cpu().float()-want.cpu().float()).abs().max().item())


with torch.inference_mode():
    for b in (1,4,32,256,2048,8192,512,1024,55,56,57,111,112,113,223,224,225,447,448,449,2,8,16,64,128,4096):
        idx=torch.randint(0,L*4,(b,K),dtype=torch.int32)
        idx[0,:4]=torch.tensor([0,L,2*L,4*L-1])
        x,s=rand(b,64),rand(b,K)
        for op,weight,device,other in [('p',P,p,x),('v',V,v,s)]:
            print('inputs',op,b,hashlib.sha256(idx.numpy().tobytes()+other.view(torch.int16).numpy().tobytes()+weight.view(torch.int16).numpy().tobytes()).hexdigest())
            run_case(op,idx,device,other,3*L,None)
    for offset in (0,15*L,N-7):
        for pad in (0,-1,N):
            ids=torch.randint(0,4*L,(115,K),dtype=torch.int32)
            ids[:,::3]=pad
            ids[-1]=pad
            run_case('p',ids,p,rand(115,64),offset,pad)
            run_case('v',ids,v,rand(115,K),offset,pad)
print('PASS 70 original PyTorch comparisons')

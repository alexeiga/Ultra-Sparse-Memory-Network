"""Standalone A5 correctness checks. No distributed initialization or model import."""
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch_npu
from ascendc_ops.lookup import gate, values, table_view, ROOT, _load
from ascendc_ops import lookup
from ascendc_ops.tiling import DEFAULTS, shape

BF=torch.bfloat16
torch.set_num_threads(2)
torch.npu.set_device(0)
torch.manual_seed(604)
print("runtime", sys.executable, torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))
records=[]
fallback_calls=0
original_fallback=lookup._fallback

def track_fallback(*args):
    global fallback_calls
    fallback_calls+=1
    return original_fallback(*args)

lookup._fallback=track_fallback


def rand(*shape):
    return torch.randn(*shape).to(BF)


def reference(op,ids,w,x,layer,offset,pad):
    # Derive addresses with signed, full-width PyTorch arithmetic.
    invalid=ids.eq(pad) if pad is not None else torch.zeros_like(ids,dtype=torch.bool)
    safe=ids.long().masked_fill(invalid,0)
    dense=w[(safe.remainder(layer)+offset).remainder(w.shape[0])].float()
    if op=='p':
        return (dense*x.float()[:,None,:]).sum(-1).masked_fill(invalid,0).to(BF)
    groups=safe//layer
    weighted=dense*x.float().masked_fill(invalid,0)[:,:,None]
    out=torch.zeros(len(ids),4,w.shape[1])
    out.scatter_add_(1,groups.unsqueeze(-1).expand_as(weighted),weighted)
    return out.flatten(1).to(BF)


def check(label,op,ids,w,x,layer,offset,pad=None,device_w=None):
    t,k=ids.shape
    fn=gate if op=='p' else values
    dev=device_w if device_w is not None else w.npu()
    view,shift=table_view(dev,layer,offset)
    assert view.untyped_storage().data_ptr()==dev.untyped_storage().data_ptr()
    expected=reference(op,ids,w,x,layer,offset,pad)
    before=fallback_calls
    got=fn(ids.npu(),dev,x.npu(),layer_rows=layer,offset=offset,padding_idx=pad)
    path='empty' if t==0 else 'torch' if fallback_calls>before else 'D'
    expected_path='empty' if t==0 else 'torch' if pad is not None or layer&(layer-1) or shift else 'D'
    assert path==expected_path,(path,expected_path,label,op)
    assert got.is_contiguous() and got.dtype==BF and got.shape==expected.shape
    actual=got.cpu()
    torch.testing.assert_close(actual,expected,atol=.016,rtol=.016)
    if pad is not None and op=='p':assert (actual[ids==pad]==0).all()
    err=(actual.float()-expected.float()).abs().max().item() if t else 0
    records.append(dict(test=label,path=path,op=op,t=t,k=k,d=w.shape[1],rows=len(w),layer=layer,
                        offset=offset,pad=pad,wrap=bool(shift),max_abs=err))
    print('PASS',label,op,t,k,w.shape[1],offset,pad,err)
    return actual


def layers():
    for op,d in [('p',64),('v',192)]:
        w=rand(262144,d)
        device_w=w.npu()
        ids=torch.randint(0,65536,(7,32),dtype=torch.int32)
        ids[0,:6]=torch.tensor([0,16383,16384,32768,49152,65535])
        x=rand(7,d if op=='p' else 32)
        for i in range(16):
            check('layer',op,ids,w,x,16384,16384*i,device_w=device_w)
        # Original problem sizes with valid IDs. Exercise many slot reuses.
        for t in (1,2,4,8,16,32,55,56,57,64,111,112,113,128,223,224,225,256,
                  447,448,449,512,1024,2048,4096,8192):
            check('dense',op,torch.randint(0,65536,(t,32),dtype=torch.int32),
                  w,rand(t,d if op=='p' else 32),16384,49152,device_w=device_w)


def variants():
    specs=[]
    for spec in DEFAULTS:
        op,k,d=spec.split(':')
        cfg=shape(op,int(k),int(d))
        specs.append(ROOT/cfg['name']/'manifest.json')
    for f in specs:
        cfg=json.loads(f.read_text())
        op,k,d=cfg['op'],cfg['k'],cfg['d']
        assert hashlib.sha256((f.parent/'cmake/packed_merge_obj_dir/device.o').read_bytes()).hexdigest()==cfg['elf']
        w=rand(1031,d)
        for t,logical,offset in [(1,k,0),(3,k-3,775),(227,k,1031+17)]:
            ids=torch.randint(0,4*256,(t,logical),dtype=torch.int32)
            check('native',op,ids,w,rand(t,d if op=='p' else logical),256,offset)
        for t,logical,offset,pad in [(1,k,0,0),(3,k,511,1031),(5,k-3,1030,-1),
                                     (113,k,1031+137,31),(227,k,-19,-100),(0,k,1,None)]:
            ids=torch.randint(0,4*257,(t,logical),dtype=torch.int32)
            if pad is not None:
                ids[:,::3]=pad
                ids[-1,:]=pad
                ids[0,1]=4*257-1
            x=rand(t,d if op=='p' else logical)
            y=check('variant',op,ids,w,x,257,offset,pad)
            if t>1:assert not y[-1].count_nonzero()
        for layer,offset,pad in [(257,0,None),(256,1023,None),(256,0,1031)]:
            ids=torch.randint(0,4*layer,(5,k),dtype=torch.int32)
            if pad is not None:ids[:,::2]=pad
            check('fallback',op,ids,w,rand(5,d if op=='p' else k),layer,offset,pad)


def uneven():
    # Each rank operates on concatenated rectangular slots, then consumers
    # trim to per-rank lengths. No HCCL calls, all shards run on one device.
    layer,offset=1024,3111
    for lengths in [(0,1,3,5),(57,32,0,13),(112,113,111,1),(0,0,0,0)]:
        m=max(lengths)
        active=torch.arange(m)[None,:]<torch.tensor(lengths)[:,None]
        mask=active.flatten()
        ids=torch.randint(0,4*layer,(4*m,32),dtype=torch.int32)
        query=rand(4*m,256)
        score=rand(2,4*m,32)
        query[~mask]=0
        score[:,~mask]=0
        tables=[(rand(8000,64),rand(8000,192)) for _ in range(4)]
        for policy in ('sentinel','random'):
            padded=ids.clone()
            pad=8000 if policy=='sentinel' else None
            if m:
                padded[~mask]=8000 if pad else torch.randint(0,m*32,padded[~mask].shape,dtype=torch.int32)
            parts=[]
            for rank,(pw,vw) in enumerate(tables):
                q=query[:,rank*64:(rank+1)*64].contiguous()
                partial=check(policy,'p',padded,pw,q,layer,offset,pad)
                assert not partial[~mask].count_nonzero()
                parts.append(partial)
            # Simulate sum and head assignment on the host.
            reduced=torch.stack(parts).float().sum(0).to(BF)
            for rank,(pw,vw) in enumerate(tables):
                weights=score[rank//2]*reduced
                y=check(policy,'v',padded,vw,weights,layer,offset,pad)
                assert not y[~mask].count_nonzero()
                # Compare trimmed outputs to an independent unpadded reference.
                trimmed=reference('v',ids[mask],vw,weights[mask],layer,offset,None)
                torch.testing.assert_close(y[mask],trimmed,atol=.016,rtol=.016)
            print('UNEVEN PASS',lengths,policy)


with torch.inference_mode():
    variants()
    uneven()
    layers()
Path(__file__).with_name('checks.json').write_text(json.dumps(records,indent=2)+'\n')
print('PASS total',len(records))

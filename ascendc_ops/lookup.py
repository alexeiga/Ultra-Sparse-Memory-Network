"""Standalone inference launcher for local A5 shards. No model or HCCL hooks."""
import ctypes as ct
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import torch
import torch_npu  # registers torch.npu
import torch.nn.functional as F

from .tiling import shape

ROOT = Path(__file__).resolve().parent / 'build'


@lru_cache(maxsize=None)
def _load(op, k, d):
    name=shape(op,k,d)['name']
    path=ROOT/name
    if not (path/'manifest.json').is_file():
        return None
    cfg=json.loads((path/'manifest.json').read_text())
    lib=path/'cmake/lib/libpacked.so'
    if (cfg.get('variant')!='D' or (cfg['op'],cfg['k'],cfg['d'],cfg['name'])!=(op,k,d,name)
            or hashlib.sha256(lib.read_bytes()).hexdigest()!=cfg['lib']):
        raise RuntimeError(f'Invalid build for {name}')
    fn=getattr(ct.CDLL(str(lib)),'aclrtlaunch_'+name)
    fn.argtypes=[ct.c_uint32]+[ct.c_void_p]*6+[ct.c_uint32]*4
    fn.restype=ct.c_uint32
    return fn


def table_view(weight, layer_rows, offset):
    """Avoid a device copy and the outer modulo for an ordinary layer slice."""
    if not isinstance(layer_rows,int) or not 0<layer_rows<=weight.shape[0]:
        raise ValueError('layer_rows must be positive and fit the table')
    if not isinstance(offset,int):
        raise TypeError('offset must be an integer row offset')
    start=offset % weight.shape[0]
    if start+layer_rows<=weight.shape[0]:
        return weight.narrow(0,start,layer_rows),0
    return weight,start


def _fallback(op,ids,weight,other,layer,offset,pad):
    """Pure PyTorch for sentinel IDs, wraparound, non-power-of-two or unbuilt shapes."""
    mask=ids.eq(-1 if pad is None else pad)
    if pad is not None:
        mask=mask | ids.eq(-1)
    safe=ids.masked_fill(mask,0)
    rows=((safe % layer)+(offset % len(weight))) % len(weight)
    data=F.embedding(rows,weight)
    if op=='p':
        result=torch.bmm(other.unsqueeze(1),data.transpose(1,2).contiguous()).squeeze(1)
        return result.masked_fill(mask,0).contiguous()
    groups=torch.div(safe,layer,rounding_mode='floor').long()
    scores=weight.new_zeros((*ids.shape,4))
    scores.scatter_(2,groups.unsqueeze(-1),other.masked_fill(mask,0).unsqueeze(-1))
    return torch.bmm(scores.transpose(1,2).contiguous(),data).flatten(1).contiguous()


def _lookup(op,ids,weight,other,*,layer_rows,offset,padding_idx=None):
    if ids.ndim!=2 or weight.ndim!=2 or other.ndim!=2:
        raise ValueError('Expected 2D IDs, table and query or scores')
    if ids.dtype!=torch.int32 or weight.dtype!=torch.bfloat16 or other.dtype!=torch.bfloat16:
        raise TypeError('Expected INT32 IDs and BF16 table and query or scores')
    if ids.device.type!='npu' or not ids.device==weight.device==other.device:
        raise ValueError('Inputs must share one NPU')
    if torch.is_grad_enabled() and (weight.requires_grad or other.requires_grad):
        raise RuntimeError('Forward only. Use inference_mode or no_grad.')
    t,k=ids.shape
    total,d=weight.shape
    if not 1<=k<=128 or not 1<=total<2**29 or total*d>2**31 or t*max(k,d*4,128)>=2**31:
        raise ValueError('Unsupported shape or index range')
    if other.shape!=(t,d if op=='p' else k):
        raise ValueError('Query must be [T,D] or scores [T,K]')
    if padding_idx is not None and (not isinstance(padding_idx,int) or not -2**31<=padding_idx<2**31):
        raise ValueError('padding_idx must fit INT32')
    view,shift=table_view(weight,layer_rows,offset)
    if not view.is_contiguous() or view.data_ptr()%32:
        raise ValueError('Table must be contiguous with a 32-byte aligned base')
    aligned=(k+15)//16*16
    with torch.npu.device(ids.device):
        if t==0:
            return weight.new_empty((0,k if op=='p' else 4*d))
        shape(op,aligned,d)  # enforce the supported static shape contract
        # This test uses host metadata only. Never scan device IDs in the fast path.
        native=padding_idx is None and not shift and (layer_rows & (layer_rows-1))==0
        fn=_load(op,aligned,d) if native else None
        if fn is None:
            return _fallback(op,ids,weight,other,layer_rows,offset,padding_idx)
        if aligned!=k:
            # ID zero is valid. Crop P outputs, or give the extra V positions zero weight.
            ids=F.pad(ids,(0,aligned-k),value=0)
            if op=='v': other=F.pad(other,(0,aligned-k),value=0)
        ids=ids.contiguous()
        other=other.contiguous()
        if other.data_ptr()%8:
            other=other.clone()
        out=weight.new_empty((t,aligned if op=='p' else 4*d))
        mask=layer_rows-1
        bits=layer_rows.bit_length()-1
        stream=torch.npu.current_stream()
        rc=fn(28,stream.npu_stream,ids.data_ptr(),view.data_ptr(),other.data_ptr(),
              out.data_ptr(),view.data_ptr(),t,mask,bits,0xffffffff)
        if rc: raise RuntimeError(f'{op} MIX launch failed: {rc}')
        for buf in (ids,view,other):
            buf.record_stream(stream)
        return out[:,:k].contiguous() if op=='p' and aligned!=k else out


def gate(ids,weight,query,*,layer_rows,offset,padding_idx=None):
    """Local P dot products. Returns [T,K] BF16 partial scores before AllReduce."""
    return _lookup('p',ids,weight,query,layer_rows=layer_rows,offset=offset,padding_idx=padding_idx)


def values(ids,weight,scores,*,layer_rows,offset,padding_idx=None):
    """V grouped reduction. IDs in [0,4*layer_rows), one BF16 score per ID."""
    return _lookup('v',ids,weight,scores,layer_rows=layer_rows,offset=offset,padding_idx=padding_idx)

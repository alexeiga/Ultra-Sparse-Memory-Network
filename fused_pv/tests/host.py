"""Device-independent checks of the gather, score layout and reduction geometry."""
import unittest

import torch

from ..shapes import PROFILES, Shape


def model_cuda(ids, p, v, query, scores, offset, cfg):
    """Emulate the b32g16 FP32 summation order for finite BF16 inputs."""
    d, k = cfg.d, cfg.k
    t = len(ids)
    idx = (ids % cfg.layer_rows + offset) % cfg.rows
    w = p[idx].float().view(t,k,-1,32,2)
    x = query.float().view(t,1,-1,32,2)
    product = w*x
    acc = torch.zeros((t,k,32))
    for j in range(product.shape[2]):
        for half in range(2):
            acc += product[:,:,j,:,half]
    for delta in (16,8,4,2,1):
        acc = acc[:,:,:delta] + acc[:,:,delta:]
    scales = (acc.bfloat16()*scores).float()
    vals = v[idx].float().view(t,k,2,d//2)
    partial = vals*scales[...,None]
    if k==32:
        partial = partial[:,:16]+partial[:,16:]
    out = torch.zeros(t,2,d//2)
    for j in range(16):
        out += partial[:,j]
    return out.reshape(t,d).bfloat16()


class Geometry(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(PROFILES[192], Shape(32,192,2592000,1295044))
        self.assertEqual(PROFILES[512], Shape(16,512,196608,196249))
        for cfg in PROFILES.values():
            k,d = cfg.k,cfg.d
            lanes, words = 512//k,d//4
            self.assertEqual({j*lanes+i for j in range(words//lanes) for i in range(lanes)},set(range(words)))
            self.assertEqual({(c%words)*4+c//words for c in range(d)},set(range(d)))
            self.assertLessEqual(4*k*d*2,65536)
            self.assertLessEqual(2*16*4*d*4,262144)
            self.assertLessEqual(2*k*d*4,65536)
            for t in range(4):
                for head in range(2):
                    strip = 2*t+head
                    self.assertEqual(strip*(d//2+1)*16, (t*d+head*d//2)*16+strip*16)

    def test_exact(self):
        gen = torch.Generator().manual_seed(23)
        for cfg in PROFILES.values():
            d,k = cfg.d,cfg.k
            for t in (1,7,113,225):
                p,v = [torch.randint(-2,3,(64,d),generator=gen).bfloat16() for _ in range(2)]
                ids = torch.randint(0,64,(t,k),generator=gen)
                query = torch.zeros(t,d,dtype=torch.bfloat16)
                query[torch.arange(t),torch.arange(t)*37%d] = 1
                scores = torch.randint(-1,2,(t,k,2),generator=gen).bfloat16()
                gate = (p[ids]*query[:,None]).sum(-1)
                expected = (v[ids]*(gate[...,None]*scores).repeat_interleave(d//2,-1)).sum(1)
                result = model_cuda(ids+7,p,v,query,scores,cfg.rows-7,cfg)
                self.assertTrue(torch.equal(result,expected))

    def test_invalid(self):
        for args in [(32,512,64,64),(16,192,64,64),(16,512,64,65)]:
            with self.assertRaises(ValueError):
                Shape(*args)


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()

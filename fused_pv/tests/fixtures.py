"""Identical seeded inputs on both hosts, including the original 192-wide fixtures."""
import hashlib
import torch

SIZES = (1, 32, 256, 512, 1024, 2048, 4096, 8192)


def fixtures(cfg, device, check):
    n, l, k, d = cfg.rows, cfg.layer_rows, cfg.k, cfg.d
    layers, step, benchmark_layer = (20, 360**2, 17) if d == 192 else (12, 128**2, 9)
    digest = hashlib.sha256()
    gen = torch.Generator().manual_seed(77)

    def upload(x):
        digest.update(x.view(torch.int16).numpy())
        return x.to(device)

    def table():
        w = torch.empty(n,d,dtype=torch.bfloat16,device=device)
        for start in range(0,n,32768):
            chunk = torch.randn(min(32768,n-start),d,generator=gen)
            w[start:start+len(chunk)].copy_(upload((chunk*0.02).bfloat16()))
        return w

    p,v = table(),table()
    cases = [(t,benchmark_layer,"random") for t in SIZES]
    if check:
        cases += [(57,i,"edge") for i in range(layers)] + [(113,layers-1,"zero"),(7,0,"half")]
        cases += [(t,layers-1,"tail") for t in (2,3,55,56,111,112,225)]
    for t,layer,case in cases:
        off = layer*step
        ids = torch.randint(l,(t,k),generator=gen)
        scores = torch.randn(t,k,2,generator=gen).bfloat16()
        q = torch.randn(t,d,generator=gen).bfloat16()
        if case == "edge":
            ids[0,:5] = torch.tensor([0,l-1,0,(n-off-1)%l,(n-off)%l])
            ids[-1].fill_(l-1)
            scores[:10,:,1] = 0
        if case == "zero":
            scores.zero_()
        if case == "half":
            scores[:,:,0] = 0
        i,s,x = map(upload,(ids,scores,q))
        yield f"{t}_{layer}_{case}", off, (i,p,v,x,s), digest.hexdigest()

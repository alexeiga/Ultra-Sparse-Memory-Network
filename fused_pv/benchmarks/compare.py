"""Validate device inputs, numerical accuracy and profiler task sequences."""
import argparse
import csv
import json
import sqlite3
from pathlib import Path
from statistics import median

import torch

from ..tests.fixtures import SIZES


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def accuracy(a5, gpu):
    torch.set_num_threads(2)
    inputs = read(gpu,"check")["hashes"]
    assert inputs == read(a5,"check")["hashes"]
    cpu = dict(map_location="cpu", weights_only=True)
    l20 = torch.load(gpu/"outputs.pt", **cpu)
    board = torch.load(a5/"outputs.pt", **cpu)
    for d in (192,512):
        for name,path in (("cuda",l20),("aiv",board),("mix",board)):
            worst = rel = count = diff = 0
            cases = 0
            for key in inputs:
                if not key.startswith(f"{d}:"):
                    continue
                ref = l20[key,"original"]
                got = path[key,name]
                torch.testing.assert_close(got,ref,atol=.016,rtol=.016)
                delta = got.double()-ref.double()
                worst = max(worst,delta.abs().max().item())
                rel = max(rel,(delta.norm()/ref.double().norm().clamp_min(1e-20)).item())
                diff += int(delta.count_nonzero())
                count += delta.numel()
                cases += 1
            assert cases == (37 if d == 192 else 29)
            print(d,name,cases,"cases",worst,rel,diff,count)


def timings(path, cuda):
    meta = read(path,"time")
    expected = read(path,"check")["hashes"]
    assert len(meta["hashes"])==16 and all(expected[k]==v for k,v in meta["hashes"].items())
    if cuda:
        db = sqlite3.connect((path/"profile.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    else:
        csv_path, = (path/"tasks").rglob("task_time*.csv")
        with csv_path.open() as f:
            tasks = list(csv.DictReader(f))
        assert len({r["stream_id"] for r in tasks})==1
        marks=[i for i,x in enumerate(tasks) if x["kernel_name"].startswith("Abs_")]
        assert len(marks)==2*len(meta["labels"])
        bounds=iter(marks)
    samples={}
    for label in meta["labels"]:
        _,d,t,name,state=label.split(":")
        if cuda:
            (a,b),=db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?",(label,))
            steps=list(db.execute("SELECT s.value,(k.end-k.start)/1000.0 FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                                  "JOIN StringIds s ON k.demangledName=s.id WHERE k.start>=? AND k.end<=? "
                                  "ORDER BY k.start",(a,b)))
        else:
            a,b=next(bounds),next(bounds)
            steps=[(x["kernel_name"],float(x["task_time(us)"])) for x in tasks[a+1:b]]
        width,rem=divmod(len(steps),15)
        assert not rem and width
        sig=[s for s,_ in steps[:width]]
        skip=int(state=="cold")
        if skip:
            assert "neg" in sig[0].lower()
        kernels=sig[skip:]
        if name=="original":
            if cuda:
                assert len(kernels)==6 and "glu_forward" in kernels[1] and "lookup_reduce_forward" in kernels[-1]
            else:
                assert sum(s.startswith("Embedding") for s in kernels)==2
        else:
            assert len(kernels)==1
            if cuda:
                assert "fused_pv" in kernels[0]
            else:
                target={"old_aiv":"um_pair2", "old_mix":"um_vcpipe"}.get(name,f"pv_{name}_{d}")
                assert kernels[0]==target+"_0"
        times=[]
        for i in range(0,len(steps),width):
            assert [s for s,_ in steps[i:i+width]]==sig
            times.append(sum(v for _,v in steps[i+skip:i+width]))
        samples[int(d),int(t),name,state]=times
    if cuda:
        db.close()
    return samples


def report(board,gpu):
    for d in (192,512):
        for state in ("hot","cold"):
            print(f"### {32 if d==192 else 16}/{d}/{d} — {state} (µs)\n")
            print("| Tokens | A5 PyTorch | A5 AIV | A5 MIX | L20 original | L20 fused | PyTorch / MIX | L20 fused / MIX |")
            print("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for t in SIZES:
                vals=[median(data[d,t,name,state][5:]) for data,name in
                      [(board,"original"),(board,"aiv"),(board,"mix"),(gpu,"original"),(gpu,"cuda")]]
                print(f"| {t:,} | "+" | ".join(f"{v:.2f}" for v in vals)+f" | {vals[0]/vals[2]:.2f}× | {vals[4]/vals[2]:.2f}× |")
            print()
    for name,data in (("aiv",board),("mix",board),("cuda",gpu)):
        if (192,1,"old_"+name,"hot") in data:
            for state in ("hot","cold"):
                ratios=[median(data[192,t,name,state][5:])/median(data[192,t,"old_"+name,state][5:]) for t in SIZES]
                print(name,state,"new / control by size",*[round(x,3) for x in ratios])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a5",type=Path)
    parser.add_argument("gpu",type=Path)
    args=parser.parse_args()
    accuracy(args.a5,args.gpu)
    report(timings(args.a5,False),timings(args.gpu,True))

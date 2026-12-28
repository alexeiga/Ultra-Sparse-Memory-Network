"""Build explicit Batch 4 MIX specializations inside a configured CANN shell."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

if __package__:
    from .tiling import DEFAULTS, GRID, shape
else:
    from tiling import DEFAULTS, GRID, shape

ROOT = Path(__file__).resolve().parent


def build(spec):
    op, k, d = spec.split(':')
    cfg = shape(op,int(k),int(d))
    name = cfg['name']
    out = ROOT/'build'/name
    out.mkdir(parents=True,exist_ok=True)
    # Keep each toolchain invocation isolated and the full source auditable.
    src = ('#define UM_ENTRY {name}\n#define UM_K {k}\n#define UM_D {d}\n#define UM_TILE {tile}\n'.format(**cfg)
           + (ROOT/op/'kernel.cpp').read_text().replace('#include "mix.h"', (ROOT/'mix.h').read_text().removeprefix('#pragma once\n')))
    if (out/'cmake').exists():
        raise FileExistsError(f'{out} already built. Use a fresh directory.')
    (out/'kernel.cpp').write_text(src)
    shutil.copyfile(ROOT/op/'CMakeLists.txt',out/'CMakeLists.txt')
    # CANN's nested preprocessing build is not reliable on incremental rebuild.
    directory=out/'cmake'
    with (out/'compile.log').open('w') as log:
        for command in [['cmake','-S','.','-B','cmake','-DCMAKE_BUILD_TYPE=Release'],
                        ['cmake','--build','cmake','-j2']]:
            subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    elf=directory/'packed_merge_obj_dir/device.o'
    syms=subprocess.check_output(['readelf','-Ws',elf],text=True)
    funcs={x.split()[-1]:int(x.split()[1],16) for x in syms.splitlines() if ' FUNC ' in x}
    helper,=[pc for s,pc in funcs.items() if s.endswith('_simt_entry')]
    assert funcs[name+'_0_mix_aiv']<helper
    for engine in ['aic','aiv']:
        with (out/(engine+'.s')).open('w') as f:
            subprocess.run(['llvm-objdump','-d',directory/f'packed_{engine}_device_dir/device.o'],stdout=f,check=True)
    for key,path in [('elf',elf),('lib',directory/'lib/libpacked.so'),('src',out/'kernel.cpp')]:
        cfg[key]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(name, 'tile',cfg['tile'],cfg['elf'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shapes',nargs='*',default=DEFAULTS,help='op:K:D e.g. v:32:192')
    parser.add_argument('-j',type=int,default=3)
    args=parser.parse_args()
    if args.shapes == ['grid']:
        args.shapes=[spec for spec in GRID if spec not in DEFAULTS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.j) as pool:
        list(pool.map(build,dict.fromkeys(args.shapes)))

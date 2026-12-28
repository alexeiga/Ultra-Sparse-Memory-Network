"""Shape selection and buffer budgets shared by the launcher and builder."""

DEFAULTS = [f'{op}:{k}:{d}' for op,d in [('p',64),('v',192)] for k in range(16,129,16)]
DEFAULTS += 'p:16:32 v:16:64 p:32:128 v:32:384 p:32:256 v:32:768'.split()
GRID = [f'{op}:{k}:{d}' for op,max_d in [('p',256),('v',768)]
        for k in range(16,129,16) for d in range(16,max_d+1,16)]


def shape(op, k, d):
    if op not in ('p','v') or not 16 <= k <= 128 or k % 16 or not 16 <= d <= (256 if op=='p' else 768) or d % 16:
        raise ValueError('Expected p|v, K=16..128 and D=16..256 (P) or 16..768 (V), both multiples of 16')
    # Partition independent outputs, never split an accumulation. P splits KNN,
    # V splits features. Reserve two L0B slots for P, one for V.
    extent, capacity = (k, 4096//d) if op == 'p' else (d, min(256,8192//k))
    tile = next((n for n in range(extent, 15, -16) if n <= capacity and extent % n == 0), None)
    if tile is None:
        raise ValueError(f'{op} K={k} D={d} does not fit the L0B budget')
    name = f'um_{op}_case_d' if (op,k,d) in [('p',32,64),('v',32,192)] else f'um_{op}_d_k{k}_d{d}'
    return dict(op=op, k=k, d=d, tile=tile, name=name, variant='D')

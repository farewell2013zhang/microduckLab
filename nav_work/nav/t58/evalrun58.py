"""t58/evalrun58.py VAR K NW NAME TAG [TAG ...]: run T53n (t58 copy of t57 seg53/con53 + T57 + T58 flags) with variant VAR on the eval chunks of TAGs,
worker K of NW (chunks i % 2). Env CHUNKS='tag:a,tag:a,...' restricts to the eval chunks starting at those frames (probe). Output chunk pkls ->
t58/out/sets/NAME/VAR/ (resumable). VAR = T53n (all T57 flags off: config asserted equal to T53n) or tokens joined by '+': V1 (add gate + seed
ownership, strict unknown, anchor gate), V1w (same, an untestable neighbour does not take the edge), V2 (rotation prior), V3 (prediction-side tau); T58: W1 (carried-zone removal on positive static evidence), W2 (V2 flow only for
seeds), W1DBG (log every W1 zone decision, no effect on output)."""
import sys, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t58'
var, K, NW, name, tags = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:]
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, D)
out = f'{D}/out/sets/{name}/{var}'; os.makedirs(out, exist_ok=True); os.makedirs(f'{D}/dev/{var}', exist_ok=True)
import eval53 as EV
assert EV.__file__.startswith(D), EV.__file__
import seg53 as SG, con53 as CN
assert SG.__file__.startswith(D) and CN.__file__.startswith(D)
EV.OUT = out; EV.D = f'{D}/dev/{var}'
# T53n = T53 frozen (t53c) with CEXT=0; every T57 flag off
base = dict(EV.FROZEN53['PS3']); SG.PS3['CEXT'] = 0
NEWPS = dict(V1=0, W1=0, W1DBG=0); NEWCP = dict(V2=0, V3=0, W2=0, W1MIN=0)
for k, v in NEWPS.items(): assert SG.PS3[k] == v, k
for k, v in NEWCP.items(): assert CN.CP[k] == v, k
cur = {k: v for k, v in SG.PS3.items() if k not in ('V1', 'V1U', 'V1A', 'W1', 'W1DBG')}
diff = {k: (base.get(k), cur.get(k)) for k in set(base) | set(cur) if base.get(k) != cur.get(k)}
assert list(diff) == ['CEXT'] and cur['CEXT'] == 0, diff
toks = [] if var == 'T53n' else var.split('+')
for t in toks:
    if t == 'V1': SG.PS3.update(V1=1, V1U=1, V1A=1)
    elif t == 'V1w': SG.PS3.update(V1=1, V1U=0, V1A=1)
    elif t == 'V2': CN.CP['V2'] = 1
    elif t == 'V3': CN.CP['V3'] = 1
    elif t == 'W1': SG.PS3['W1'] = 1
    elif t == 'W2': CN.CP['W2'] = 1
    elif t == 'W2b': CN.CP['W2'] = 2
    elif t == 'W1DBG': SG.PS3['W1DBG'] = 1
    else: raise SystemExit(f'unknown token {t}')
print('VAR', var, 'PS3', SG.PS3, 'CP flags', {k: CN.CP[k] for k in ('W2', 'W1MIN', 'V2', 'V2TS', 'V2ROT', 'V3', 'V3F', 'V3ROT', 'V3REL', 'V3LOW', 'EB', 'OWNT', 'OWNC', 'OWNW')}, flush=True)
if os.environ.get('CHUNKS'):
    want = {(c.split(':')[0], int(c.split(':')[1])) for c in os.environ['CHUNKS'].split(',')}
    _ch = EV.chunks
    EV.chunks = lambda tag, T: [ab for ab in _ch(tag, T) if (tag, ab[0]) in want]
for k in ([0, 1] if NW == 1 else [K]): EV.run(k, tags)

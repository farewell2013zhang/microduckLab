"""T60 copy of t59/evalrun59.py (only D / ROOT / K-file paths changed; detector code untouched). Original doc:
t60/evalrun60.py DET K NW NAME TAG [TAG ...]: run DET = T47 (frozen t53/e47, as t53d/evalrun.py T47) or NEW (= V1w+W1+W2b, t58 code with
the exact token logic of t58/evalrun58.py) on the case chunks of TAGs, worker K of NW (NW=1: both halves). Output t59/out/sets/NAME/DET/*.pkl
(resumable). NO detector change: only the input layer differs from the T58 runs -
  * every path the eval modules read (diag45/out, t53/runs, t53/seg, t34/runs) points into t60/root (symlinks to the t59 twin recordings
    and to the converted vision-sim sequences t59/vsim, see vsim59.py);
  * intrinsics: if t60/K/TAG.json exists (vision-sim), ref46.KF / KH are set to that sequence's K (same half-res formula as ref46)
    before each chunk, else the twin K (ref46 default) is restored. Image size is the twin's (360x640 portrait) for every source."""
import sys, os, json
import numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t60'; ROOT = f'{D}/root'   # T59ROOT: id check only
det, K, NW, name, tags = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:]
out = f'{D}/out/sets/{name}/{det}'; os.makedirs(out, exist_ok=True); os.makedirs(f'{D}/dev/{det}', exist_ok=True)
if det == 'T47':
    src = f'{N}/t53/e47'
    sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, src)
    import eval47 as EV
    assert EV.__file__.startswith(src), EV.__file__
else:
    assert det == 'NEW', det
    T58 = f'{N}/t58'
    sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, T58)
    import eval53 as EV
    import seg53 as SG0, con53 as CN
    assert EV.__file__.startswith(T58) and SG0.__file__.startswith(T58) and CN.__file__.startswith(T58)
    # --- identical to t58/evalrun58.py for VAR = V1w+W1+W2b
    base = dict(EV.FROZEN53['PS3']); SG0.PS3['CEXT'] = 0
    NEWPS = dict(V1=0, W1=0, W1DBG=0); NEWCP = dict(V2=0, V3=0, W2=0, W1MIN=0)
    for k, v in NEWPS.items(): assert SG0.PS3[k] == v, k
    for k, v in NEWCP.items(): assert CN.CP[k] == v, k
    cur = {k: v for k, v in SG0.PS3.items() if k not in ('V1', 'V1U', 'V1A', 'W1', 'W1DBG')}
    diff = {k: (base.get(k), cur.get(k)) for k in set(base) | set(cur) if base.get(k) != cur.get(k)}
    assert list(diff) == ['CEXT'] and cur['CEXT'] == 0, diff
    SG0.PS3.update(V1=1, V1U=0, V1A=1); SG0.PS3['W1'] = 1; CN.CP['W2'] = 2
    print('NEW = V1w+W1+W2b PS3', SG0.PS3, 'CP', {k: CN.CP[k] for k in ('W2', 'W1MIN', 'V2', 'V3')}, flush=True)
import ref46 as M, render44 as R4
EV.OUT = out; EV.D = f'{D}/dev/{det}'
# input layer: paths
M.N = ROOT; M.RUNS = f'{ROOT}/t53/runs'; EV.N = ROOT; R4.RUNS = f'{ROOT}/t34/runs'
# input layer: intrinsics per sequence
KF0, KH0 = M.KF.copy(), M.KH.copy()
def setK(tag):
    p = f'{D}/K/{tag}.json'
    if os.path.exists(p):
        KF = np.array(json.load(open(p))['K'], float); KH = KF.copy(); KH[:2] /= M.S2
        KH[0, 2] = (KF[0, 2] + 0.5) / M.S2 - 0.5; KH[1, 2] = (KF[1, 2] + 0.5) / M.S2 - 0.5
    else: KF, KH = KF0, KH0
    M.KF = KF.copy(); M.KH = KH.copy()
SG = EV.SG
_run = SG.run
def run_k(clip, *a, **k):
    setK(clip.tag); return _run(clip, *a, **k)
SG.run = run_k
if os.environ.get('CHUNKS'):   # id check only: restrict to the chunks starting at tag:frame (as t58/evalrun58)
    want = {(c.split(':')[0], int(c.split(':')[1])) for c in os.environ['CHUNKS'].split(',')}
    _ch = EV.chunks
    EV.chunks = lambda tag, T: [ab for ab in _ch(tag, T) if (tag, ab[0]) in want]
print('DET', det, 'ROOT', ROOT, 'tags', tags, flush=True)
if det == 'T47':
    EV.TAGS = tags
    for k in ([0, 1] if NW == 1 else [K]): EV.run(k)
else:
    for k in ([0, 1] if NW == 1 else [K]): EV.run(k, tags)

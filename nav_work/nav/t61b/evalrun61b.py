"""t61/evalrun61.py CFG K NW NAME ROOT TAG [TAG ...]: run NEW (= V1w+W1+W2b exactly as t59/evalrun59.py) or NEW + T61 tokens on the eval chunks
of TAGs, worker K of NW. CFG = 'NEW' or 'NEW+tok+tok', tokens: SB (bounded gain in fit_pixels), S1 (contradiction-cluster seeds), S1nb (S1
without the coherent-motion BVEL check), S2 (body without a colour zone), S3 (compensated local change), S4 (appeared object).
ROOT: twin (t58 tune / seen233 default paths), t59 (t59/root: twin fresh + vision-sim, per-sequence K), t60 (old yard), t61 (y61 yard).
Output t61/out/sets/NAME/CFG/*.pkl (resumable). Env CHUNKS='tag:a,...' restricts chunks (dev). Seg module = t61/seg61 (t58/seg53 + flags)."""
import sys, os, json
import numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t61'
cfg, K, NW, name, rootk, tags = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:]
out = f'{N}/t61b/out/sets/{name}/{cfg}'; os.makedirs(out, exist_ok=True)
T58 = f'{N}/t58'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, T58); sys.path.insert(0, D)
import eval53 as EV
import seg53 as SG0, con53 as CN
assert EV.__file__.startswith(T58) and SG0.__file__.startswith(T58) and CN.__file__.startswith(T58)
# --- identical to t59/evalrun59.py for NEW
base = dict(EV.FROZEN53['PS3']); SG0.PS3['CEXT'] = 0
NEWPS = dict(V1=0, W1=0, W1DBG=0); NEWCP = dict(V2=0, V3=0, W2=0, W1MIN=0)
for k, v in NEWPS.items(): assert SG0.PS3[k] == v, k
for k, v in NEWCP.items(): assert CN.CP[k] == v, k
cur = {k: v for k, v in SG0.PS3.items() if k not in ('V1', 'V1U', 'V1A', 'W1', 'W1DBG')}
diff = {k: (base.get(k), cur.get(k)) for k in set(base) | set(cur) if base.get(k) != cur.get(k)}
assert list(diff) == ['CEXT'] and cur['CEXT'] == 0, diff
SG0.PS3.update(V1=1, V1U=0, V1A=1); SG0.PS3['W1'] = 1; CN.CP['W2'] = 2
# --- t61 seg module with the same state
import seg61 as SG, seeds61 as SD, ref46 as M, ref51 as R9, render44 as R4
assert SG.__file__.startswith(D)
SG.PS.update(SG0.PS); SG.PS3.update(SG0.PS3); EV.SG = SG
toks = cfg.split('+'); assert toks[0] == 'NEW', cfg
for t in toks[1:]:
    if t == 'SB': M.fit_pixels = SD.fit_pixels_bounded
    elif t == 'S1': SG.PS3['S1'] = 1
    elif t == 'S1nb': SG.PS3.update(S1=1, S1BV=0)
    elif t == 'S2': R9.fill_body50 = SD.make_fill(R9.fill_body50, lambda: True)
    elif t == 'S3': SG.PS3['S3'] = 1
    elif t == 'S4': SG.PS3['S4'] = 1
    elif '=' in t:   # dev overrides: key=value for seeds61.SP / corr61.CP
        k_, v_ = t.split('='); tgt = SD.SP if k_ in SD.SP else SD.CR.CP; tgt[k_] = type(tgt[k_])(eval(v_)) if not isinstance(tgt[k_], tuple) else eval(v_)
    else: raise SystemExit(f'unknown token {t}')
print('CFG', cfg, 'PS3', SG.PS3, 'CP W2', CN.CP['W2'], 'SP', SD.SP, 'CR', SD.CR.CP, flush=True)
EV.OUT = out; EV.D = f'{N}/t61b/dev/run_{name}_{cfg}_{K}'
ROOTS = dict(twin=None, t59=f'{N}/t59/root', t60=f'{N}/t60/root', t61=f'{D}/root')
ROOT = ROOTS[rootk]
if ROOT:
    M.N = ROOT; M.RUNS = f'{ROOT}/t53/runs'; EV.N = ROOT; R4.RUNS = f'{ROOT}/t34/runs'
KF0, KH0 = M.KF.copy(), M.KH.copy()
def setK(tag):
    p = f'{N}/t59/vsim/K/{tag}.json'
    if rootk == 't59' and os.path.exists(p):
        KF = np.array(json.load(open(p))['K'], float); KH = KF.copy(); KH[:2] /= M.S2
        KH[0, 2] = (KF[0, 2] + 0.5) / M.S2 - 0.5; KH[1, 2] = (KF[1, 2] + 0.5) / M.S2 - 0.5
    else: KF, KH = KF0, KH0
    M.KF = KF.copy(); M.KH = KH.copy()
_run = SG.run
def run_k(clip, *a, **k):
    setK(clip.tag); return _run(clip, *a, **k)
SG.run = run_k
if os.environ.get('CHUNKS'):
    want = {(c.split(':')[0], int(c.split(':')[1])) for c in os.environ['CHUNKS'].split(',')}
    _ch = EV.chunks
    EV.chunks = lambda tag, T: [ab for ab in _ch(tag, T) if (tag, ab[0]) in want]
if os.environ.get('FR'):   # dev only: one explicit frame range per tag ('a-b')
    a_, b_ = map(int, os.environ['FR'].split('-')); EV.chunks = lambda tag, T: [[a_, b_]]
print('ROOT', rootk, ROOT, 'tags', tags, flush=True)
for k in ([0, 1] if NW == 1 else [K]): EV.run(k, tags)
if SD.REJ:
    import pickle; pickle.dump([(t, f, np.packbits(m), w) for t, f, m, w in SD.REJ], open(f'{out}/s4rej_{K}_{os.getpid()}.pkl', 'wb'))

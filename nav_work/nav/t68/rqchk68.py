"""t68/rqchk68.py KIND SET DIR TAG [TAG ...] (SCORER only, uses truth): re-acquisitions (hold log events kind=reacq in DIR/hold_*.jsonl) right /
wrong at the re-acquired frame, and every re-acquired-chain region (id >= 300000) on / wrong, with the heldchk64 rules (on = >= 30 % within
truth + 8 px or >= 75 px; wrong = < 10 % within truth + 16 px and, yard, not on a neutral plant). Prints one JSON line; env WL=file writes
the wrong re-acquisition list (tag, frame, obj)."""
import sys, os, glob, pickle, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
kind, st, dd, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.path.insert(0, f'{N}/t66'); import common61b as C
import numpy as np, cv2
if kind == 't59':
    sys.path.insert(0, f'{N}/t59'); import sc59, truth59 as TR
elif kind == 'twin':
    for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44'): sys.path.insert(0, p)
    import truth58 as TR
if kind != 'yard': TR.patch(C.M)
import lk51 as LK
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
def dil(m, k): return cv2.dilate(m.astype(np.uint8), k) > 0
TD = os.environ.get('TD', f'{N}/t61')
EV = {}
for fn in sorted(set(glob.glob(f'{dd}/hold_*.jsonl') + glob.glob(f'{os.path.dirname(dd.rstrip("/"))}/hold_*.jsonl'))):
    for l in open(fn):
        e = json.loads(l)
        if e.get('kind') == 'reacq': EV[(e['tag'], e['g'], 300000 + e['obj'])] = e
tot = dict(reacq=0, right=0, wrong=0, other=0, dropped=0, regions=0, on=0, rwrong=0); WL = []; WR = []
for tag in tags:
    clip = C.clip_of(st, tag)
    if kind != 'yard': S = TR.seg(tag)
    for fn in sorted(glob.glob(f'{dd}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        evf = {k for k in EV if k[0] == tag}
        for f, v in c['frames'].items():
            hv = {oi: C.up(p) for oi, p in v if oi >= 300000}
            ks = [k for k in evf if k[1] == f]
            if not hv and not ks: continue
            if kind == 'yard':
                cl = cv2.imread(f'{TD}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
                if cl is None: continue
                from_half = lambda m: cv2.resize(m.astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST) > 0
                tmh = from_half(cl >= 10); neu = from_half((cl >= 1) & (cl <= 3))
            else:
                tmh = LK.truth_half(S, clip.Z, f, C.R4); neu = np.zeros_like(tmh)
            d8, d16 = dil(tmh, K9), dil(tmh, K17)
            def cls(m):
                a = m.sum()
                if (m & d8).sum() >= 0.3 * a or (m & d8).sum() >= 75: return 'on'
                if (m & d16).sum() < 0.1 * a and not ((m & dil(neu, K9)).sum() >= 0.5 * a): return 'wrong'
                return 'other'
            for oi, m in hv.items():
                q = cls(m); tot['regions'] += 1; tot['on'] += q == 'on'; tot['rwrong'] += q == 'wrong'
                if q == 'wrong': WR.append((tag, int(f), int(oi - 300000)))
            for k in ks:
                tot['reacq'] += 1
                if k[2] not in hv: tot['dropped'] += 1; continue
                q = cls(hv[k[2]]); tot[{'on': 'right', 'wrong': 'wrong', 'other': 'other'}[q]] += 1
                if q == 'wrong': WL.append((tag, int(f), int(k[2] - 300000)))
if os.environ.get('WL'): json.dump(dict(reacq=WL, regions=WR), open(os.environ['WL'], 'w'))
print(json.dumps(dict(dir=dd, **tot)))

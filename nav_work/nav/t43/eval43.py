"""t43/eval43.py (copy of t39/eval39.py, json to t43/res) SET BASE ARM [ARM..]: design 055 T39 offline twin table (fair36 metrics on v38 frames t28/sc/frames_TAG_rp_X_v38.npz).
SET old = the 12 t9 tuning recordings, new = the 12 t9n re-recordings (smooth mover). Per arm vs BASE: rec-mean diff [95 % bootstrap CI over
recordings] and #recs better for kept3 / fk / fk2 / AW/trk / vw, pooled kept3 / fk / fk2, behaviour proxies (tracking %, untracked-run
mean s, first lock s). Prints a markdown table; json to t39/res/eval39_SET.json (appended per arm)."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t36'); import fair36 as F36
SET, BASE, ARMS = sys.argv[1], sys.argv[2], sys.argv[3:]
pre = 't9' if SET == 'old' else 't9n'
TAGS = [f'{pre}{a}_l_s{s}' for a in ('b', 'f1', 'f2', 'f12') for s in (37, 39, 42)]


def beh(path):
    z = np.load(path); trk = z['trk'].astype(bool); n = len(trk)
    runs = []; c = 0
    for x in trk:
        if not x: c += 1
        elif c: runs.append(c); c = 0
    first = np.argmax(trk) / 15 if trk.any() else n / 15
    return dict(trk=100 * trk.mean(), gap=np.mean(runs) / 15 if runs else 0.0, first=first)


def load(arm):
    R = {}
    for t in TAGS:
        f = f'{N}/t28/sc/frames_{t}_rp_{arm}_v38.npz'
        if os.path.exists(f): R[t] = F36.rec(f, t) | beh(f)
    return R


rng = np.random.default_rng(0)
B = load(BASE); out = {}
pb = F36.pooled(B)
print(f'SET {SET} base {BASE}: recs {len(B)} pooled kept3 {pb["kept3"]:.1f} fk {pb["fk"]:.1f} fk2 {pb["fk2"]:.1f} | rec-mean kept3 {np.mean([B[t]["kept3"] for t in B]):.1f} '
      f'fk {np.mean([B[t]["fk"] for t in B]):.1f} AW {np.mean([B[t]["aw"] for t in B]):.1f} vw {np.mean([B[t]["vw"] for t in B]):.1f} trk {np.mean([B[t]["trk"] for t in B]):.1f} '
      f'gap {np.mean([B[t]["gap"] for t in B]):.2f}s first {np.mean([B[t]["first"] for t in B]):.1f}s')
out[BASE] = dict(pooled=pb, per_rec=B)
print('| arm | recs | kept3 | fk | fk2 | AW/trk | vw | pooled kept3/fk/fk2 | trk % | gap s | first s |\n|---|---|---|---|---|---|---|---|---|---|---|')
for a in ARMS:
    A = load(a); ts = [t for t in TAGS if t in A and t in B]
    if not ts: print(f'| {a} | 0 |'); continue
    cells = []; res = {}
    for k in ('kept3', 'fk', 'fk2', 'aw', 'vw'):
        d = np.array([A[t][k] - B[t][k] for t in ts]); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        good = int(((d < 0) if k in ('aw', 'vw') else (d > 0)).sum())
        res[k] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), good)
        cells.append(f'{d.mean():+.2f} [{res[k][1]:+.2f},{res[k][2]:+.2f}] {good}')
    pa = F36.pooled({t: A[t] for t in ts})
    bh = {k: float(np.mean([A[t][k] - B[t][k] for t in ts])) for k in ('trk', 'gap', 'first')}
    print(f'| {a} | {len(ts)} | ' + ' | '.join(cells) + f' | {pa["kept3"]:.1f}/{pa["fk"]:.1f}/{pa["fk2"]:.1f} | {bh["trk"]:+.1f} | {bh["gap"]:+.2f} | {bh["first"]:+.1f} |')
    out[a] = dict(diff=res, pooled=pa, beh=bh, per_rec=A)
os.makedirs(f'{N}/t43/res', exist_ok=True)
fn = f'{N}/t43/res/eval43_{SET}.json'; J = json.load(open(fn)) if os.path.exists(fn) else {}
J.update({f'{BASE}|{k}': v for k, v in out.items()}); json.dump(J, open(fn, 'w'), default=float, indent=0)

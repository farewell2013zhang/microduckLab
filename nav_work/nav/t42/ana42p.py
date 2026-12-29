"""t42/ana42p.py: calibration of the colour-edge motion test from probe replays (t42/chk/probe_TAG.jsonl) vs c3m3 truth labels
(t28/sc/frames_TAG_rp_c3c_v38.npz: on / trk by recording frame i). Per still tracked frame: on (lock on target) vs W (tracked, not on).
Prints verdict rates for a grid of (MF, CMIN) and a window (first WIN still frames of each lock id) simulation. Summary only."""
import json, glob, os, sys, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
F = []   # (tag, id, i, on, mf, cond, ex, ne)
for p in sorted(glob.glob(f'{N}/t42/chk/probe_*.jsonl')):
    tag = os.path.basename(p)[6:-6]
    z = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz'); on = z['on']; trk = z['trk']
    for L in open(p):
        r = json.loads(L); fx = r.get('fx42')
        if not fx or r['st'] != 'track': continue
        i = r['i']
        if i >= len(on) or not trk[i]: continue
        e = fx['ev']
        F.append((tag, r['id'], i, bool(on[i]), None if e is None else e['mf'], None if e is None else e['cond'], None if e is None else e['ex'], None if e is None else e['ne']))
print('still tracked frames', len(F), 'on', sum(f[3] for f in F), 'W', sum(not f[3] for f in F), 'no evidence', sum(f[4] is None for f in F))
E = [f for f in F if f[4] is not None]
on = np.array([f[3] for f in E]); mf = np.array([f[4] for f in E]); cd = np.array([f[5] for f in E]); ex = np.array([abs(f[6]) for f in E])
def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(len(s)); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 - 1) / 2) / max(n1 * n0, 1)
print(f'AUC mf on>W {auc(mf, on):.3f}  |ex| {auc(ex, on):.3f}  cond {auc(cd, on):.3f}')
for q in (10, 25, 50, 75, 90):
    print(f'  pct{q}: mf on {np.percentile(mf[on], q):.3f} W {np.percentile(mf[~on], q):.3f} | cond on {np.percentile(cd[on], q):.3f} W {np.percentile(cd[~on], q):.3f}')
print('frame verdicts (move / still / cannot tell) share of on | of W:')
for MF in (0.1, 0.15, 0.25, 0.35):
    for CM in (0.05, 0.08, 0.15):
        mv = (mf >= MF) | (ex >= 0.02); st = ~mv & (mf < 0.5 * MF) & (cd >= CM)
        print(f'  MF {MF:.2f} CMIN {CM:.2f}: on {mv[on].mean():.2f}/{st[on].mean():.2f}/{(~mv & ~st)[on].mean():.2f}  W {mv[~on].mean():.2f}/{st[~on].mean():.2f}/{(~mv & ~st)[~on].mean():.2f}')
# window simulation: first WIN still frames with evidence of each lock id; label = majority on
from collections import defaultdict
G = defaultdict(list)
for f in F: G[(f[0], f[1])].append(f)
for WIN in (3, 4, 6):
    for MF, CM in ((0.15, 0.08), (0.25, 0.08), (0.25, 0.15), (0.35, 0.08)):
        res = {'on': [0, 0, 0], 'W': [0, 0, 0]}
        for k, fs in G.items():
            fs = fs[:WIN]
            if len(fs) < 2: continue
            lab = 'on' if np.mean([f[3] for f in fs]) >= 0.5 else 'W'
            v = []
            for f in fs:
                if f[4] is None: v.append(None); continue
                if f[4] >= MF or abs(f[6]) >= 0.02: v.append('move')
                elif f[4] < 0.5 * MF and f[5] >= CM: v.append('still')
                else: v.append(None)
            nm, ns, n = v.count('move'), v.count('still'), len(v)
            d = 0 if (nm * 2 >= n and nm > 0) else (1 if ns * 2 > n else 2)
            res[lab][d] += 1
        print(f'window WIN {WIN} MF {MF} CMIN {CM}: locks on ok/rej/unk {res["on"]}  W ok/rej/unk {res["W"]}')

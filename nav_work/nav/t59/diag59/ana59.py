"""t59/diag59/ana59.py TAG F0 F1: per-frame table from t59/diag59/out/TAG.diag.pkl (truth = mover). Prints for each frame: truth area,
mover px (z>=Z0) on/near the truth, seed regions touching the truth (regs/cand, fit), fill_body result, bodies (strict + failed tests),
con53 contradicting px on the truth outline split by side (lower = floor side, upper = backdrop side), tau on truth px vs frame median,
seed vetoes (body_test), carry info of each object. Writes the table to t59/diag59/out/TAG_table.txt"""
import sys, os, pickle
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR
tag, F0, F1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb'))
S = TR.seg(tag); Z = dict(npx=S['npx'])
K5 = np.ones((5, 5), np.uint8)
def tmask(f): return LK.truth_half(S, Z, f, R4)
out = []
def P(s): print(s); out.append(s)
for f in range(F0, F1 + 1):
    tm = tmask(f); a = int(tm.sum()); Fr = R['F'][f]
    if a == 0: P(f'--- f{f} no truth'); continue
    ys, xs = np.nonzero(tm); cy, cx = ys.mean(), xs.mean()
    td = cv2.dilate(tm.astype(np.uint8), K5) > 0; ring = (cv2.dilate(tm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~td
    tex_t = int((Fr['tex'] & td).sum()); mv_t = int((Fr['mv'] & td).sum()); zb = Fr['zbest'].astype(np.float32)
    P(f'--- f{f} t{R["T"][f]:.2f} speed {R["tspeed"][f]:.2f} truth {a}px c({cx:.0f},{cy:.0f}) tex(dil2) {tex_t} moverpx(z>=5) {mv_t} '
      f'z on truth tex: med {np.median(zb[Fr["tex"] & td]) if tex_t else 0:.1f} p90 {np.percentile(zb[Fr["tex"] & td], 90) if tex_t else 0:.1f}; frame mover px {int(Fr["mv"].sum())}')
    P(f'   sig per lag {np.round(Fr["sig"], 2).tolist()}')
    if 'medD' in Fr: P(f'   median|D| per lag {np.round(Fr["medD"], 2).tolist()} lags {Fr["lag"].tolist()}')
    for kind in ('regs', 'cand'):
        for g in Fr[kind]:
            ov = int((g['mask'] & td).sum())
            if ov: P(f'   seed region {kind} npx {g["npx"]} ov {ov}/{int(g["mask"].sum())} fit {{{", ".join(f"{k}: {np.round(v, 2) if not isinstance(v, (list, bool, type(None))) else v}" for k, v in g["fit"].items())}}}')
    for fi in R['fill'].get(f, []):
        if (fi['seed'] & td).any(): P(f'   fill: seed ov {int((fi["seed"] & td).sum())} -> body {None if fi["body"] is None else int(fi["body"].sum())} zone info {fi["info"]}')
    for bi, b in enumerate(R['bodies'].get(f, [])):
        ov = int((b['body'] & td).sum())
        if ov:
            v = b['ver'] or {}
            P(f'   body {bi} {b["kind"]} area {b["area"]} ov {ov} ok {b["ok"]} strict {b["strict"]} vote w{b["vw"]} a{b["va"]} tests {b["tests"]} m50why {b["m50why"]}')
            P(f'      wins {[{k: (round(x, 2) if isinstance(x, float) else x) for k, x in w.items()} for w in v.get("wins", [])]} traj {v.get("traj")}')
    for key in ('maps', 'maps2'):
        if f not in R[key]: continue
        mp = R[key][f]; con = mp['con']
        if key == 'maps2' and f in R['maps']: con = con & R['maps'][f]['con']; lab = 'W2b both-rot con'
        else: lab = 'con (free rot)' if key == 'maps' else 'con'
        ob = td & mp['sel']; lo = ob & (np.arange(M.H)[:, None] > cy); up = ob & ~lo
        P(f'   {lab}: truth tested px {int(ob.sum())} con {int((con & ob).sum())} (lower/floor side {int((con & lo).sum())}/{int(lo.sum())}, upper/backdrop side {int((con & up).sum())}/{int(up.sum())}) cons {int((mp["cons"] & ob).sum())}; ring con {int((con & ring).sum())}/{int((ring & mp["sel"]).sum())}')
        if 'roi' in mp and key == 'maps':
            r = mp['roi']; inr = td[r['ys'], r['xs']]
            if inr.any():
                tau = r['tau'][:, inr].astype(np.float32); e = r['e'][:, inr].astype(np.float32); V = r['V'][:, inr]
                tmed = np.array([np.median(tau[j][V[j]]) if V[j].any() else np.nan for j in range(len(tau))])
                emed = np.array([np.median(np.abs(e[j][V[j]])) if V[j].any() else np.nan for j in range(len(tau))])
                nv = V.sum(1)
                P(f'   truth px: valid per lag {nv.tolist()}')
                P(f'   truth px: tau med per lag {np.round(tmed, 2).tolist()}; frame tau med {np.round(mp["tau_med"], 2).tolist()}')
                P(f'   truth px: |e| med per lag {np.round(emed, 2).tolist()}; rho med {np.median(r["rho"][inr]):.2f}')
    for e in R['excl'].get(f, []):
        if (e['body'] & td).any(): P(f'   seed_excl: body {int(e["body"].sum())} excluded px in body band {int((e["ex"] & (cv2.dilate(e["body"].astype(np.uint8), K5) > 0)).sum())} {e["log"]}')
    for bt in R['btest']:
        if bt['f'] == f and bt['body'] is not None and (bt['body'] & td).any():
            P(f'   body_test @{bt["fn"]}:{bt["line"]} area {bt["area"]} moving {bt["mv"]} {bt["info"]}')
    for oi, o in R['res'].items():
        if f in o['track']:
            m = o['track'][f]; P(f'   object {oi} [{o["start"]}-{o["end"]}] track {int(m.sum())} px, on truth {int((m & td).sum())} info {o["info"].get(f)}')
open(f'{DG}/out/{tag}_table.txt', 'w').write('\n'.join(out) + '\n')

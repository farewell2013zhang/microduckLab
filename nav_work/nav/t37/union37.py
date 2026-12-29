"""t37/union37.py: T37 rough upper estimate for direction 2: union of frame-wise removals by T29 nt4 (c3m3 W frames not wrong in nt4; nt4's
own on losses counted: c3m3 on frames not on in nt4), the world-static gate (ws37 realistic pose A 3 / B 0.08) and deferred birth 60/30.
Appends to res/sum37.md."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37/res'; sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t18')
from fair36 import masks
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
FPX = 180 / np.tan(np.radians(22.5)); CX, CY = 179.5, 319.5; K = 10
def wsgate(z, tag):
    n = len(z['trk']); rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); Rm, Cm = rs['Rr_cv'][:n], rs['Cr'][:n]
    rows = [json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')][:n]
    U, V = z['U'], z['V']; bot = np.array([r['bb'][3] if r.get('bb') else np.nan for r in rows], float)
    dw = np.einsum('nij,nj->ni', Rm, np.stack([(U - CX) / FPX, (V - CY) / FPX, np.ones(n)], 1)); dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    fw = np.einsum('nij,nj->ni', Rm, np.stack([(U - CX) / FPX, (bot - CY) / FPX, np.ones(n)], 1))
    tt = -Cm[:, 2] / np.where(fw[:, 2] < -1e-3, fw[:, 2], np.nan); fp = Cm[:, :2] + tt[:, None] * fw[:, :2]
    fok = np.isfinite(tt) & (tt > 0) & (np.hypot(*(fp - Cm[:, :2]).T) < 6); g = np.zeros(n, bool); ts = z['sim_t']
    for i in range(K, n):
        j = i - K
        if not (z['trk'][i] and z['trk'][j] and z['ep'][i] == z['ep'][j]) or not (np.isfinite(dw[i]).all() and np.isfinite(dw[j]).all()): continue
        dt = max(ts[i] - ts[j], 1e-3); wr = np.degrees(np.arccos(np.clip(dw[i] @ dw[j], -1, 1))) / dt
        fs = np.hypot(*(fp[i] - fp[j])) / dt if (fok[i] and fok[j]) else np.nan
        g[i] = wr < 3 and not (fs >= 0.08)
    return g
def defer(z, X=60, Y=30):
    n = len(z['trk']); d = np.zeros(n, bool); ep = z['ep']
    for i in range(n):
        if ep[i] >= 0 and (i == 0 or ep[i - 1] != ep[i]) and z['rate'][i] >= X:
            j = i
            while j < n and ep[j] == ep[i] and z['rate'][j] >= Y: d[j] = True; j += 1
    return d
rw = ro = rf = Tn = Wn = W = T = fk0 = fkon0 = 0; am = []
for t in TAGS:
    z = dict(np.load(f'{O}/fr37_{t}.npz')); Wz = z['trk'] & ~z['on']; fk = masks(z['vis'], z['speed'])[1]; n = len(Wz)
    f = np.load(f'{N}/t29/sc/frames_{t}_rp_nt4_v19.npz'); m = min(n, len(f['trk']))
    ntw = np.zeros(n, bool); ntw[:m] = (Wz[:m] & ~(f['trk'] & ~f['on'])[:m]); nto = np.zeros(n, bool); nto[:m] = z['on'][:m] & ~f['on'][:m].astype(bool)
    d = z['trk'] & (ntw | nto | wsgate(z, t) | defer(z))
    rw += int((d & Wz).sum()); ro += int((d & z['on']).sum()); rf += int((d & z['on'] & fk).sum()); W += int(Wz.sum()); T += int(z['trk'].sum())
    tn = int((z['trk'] & ~d).sum()); wn = int((Wz & ~d).sum()); Tn += tn; Wn += wn; am.append(100 * wn / max(tn, 1)); fk0 += int(fk.sum()); fkon0 += int((fk & z['on']).sum())
s = (f'\n## Union nt4 + world-static (A3/B0.08) + deferred birth 60/30 (rough upper estimate for a combined score)\n\n'
     f'W removed {rw} ({100*rw/W:.1f} %), on removed {ro}, fk-on removed {rf}; AW/trk pooled {100*Wn/Tn:.1f} rec-mean {np.mean(am):.1f}; fk {100*(fkon0-rf)/fk0:.1f} (base {100*fkon0/fk0:.1f})')
print(s); open(f'{O}/sum37.md', 'a').write(s + '\n')

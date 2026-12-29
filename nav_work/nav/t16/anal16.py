"""t16/anal16.py SUF: per-lock window features from out/TAG.feat_rp_SUF.jsonl (c3 replay, FEAT=1) vs truth frames_TAG_rp_SUF_v.npz.
Lock label: on-target share of its tracked frames in its first 30 frames (>= 0.5 correct, else wrong).
Per window NW (net frames): locks surviving NW net frames, AUC (correct vs wrong) of each window component and Z,
cost/benefit at Z thresholds. Details -> t16/anal14_SUF.json; short summary printed."""
import sys, json, math, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t16'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
suf = sys.argv[1]; TE = 4.0


def auc(p, n):
    p = np.asarray(p, float); n = np.asarray(n, float)
    if len(p) == 0 or len(n) == 0: return float('nan')
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))


def comps(W, nw):
    ek = [x['e'] for x in W if x['e'] is not None]
    fe = sum(e >= TE for e in ek) / len(ek) if ek else 0.0
    ws = [x['w'] for x in W if x['w'] is not None]; fw = min(1.0, np.mean(ws) / 0.5) if ws else 0.0
    ds = [(x['dx'], x['dy']) for x in W if x['dx'] is not None]
    sx = sum(d[0] for d in ds); sy = sum(d[1] for d in ds); sl = sum(math.hypot(*d) for d in ds)
    st = math.hypot(sx, sy) / sl if sl > 1e-6 else 0.0
    tv = min(1.0, math.hypot(sx, sy) / (8.0 * nw / 3.0))
    ih = [x['iouh'] - x['ious'] for x in W if x.get('iouh') is not None and x.get('ious') is not None]
    return dict(fe=fe, fw=fw, st=st, tv=tv, Z=fe + fw + st + tv, ih=float(np.mean(ih)) if ih else 0.0,
                emed=float(np.median(ek)) if ek else 0.0, wmean=float(np.mean(ws)) if ws else 0.0, trv=math.hypot(sx, sy))


locks = []
for t in RECS:
    try:
        F = [json.loads(l) for l in open(f'{O}/out/{t}.feat_rp_{suf}.jsonl')]; Z = np.load(f'{O}/frames_{t}_rp_{suf}_v.npz')
    except FileNotFoundError:
        continue
    trk, on, vis = Z['trk'], Z['on'], Z['vis']
    by = {}
    for f in F: by.setdefault(f['L'], []).append(f)
    for L, fs in by.items():
        r0 = fs[0]['r']; r1 = fs[-1]['r']
        seg = [i for i in range(r0, min(r0 + 30, len(trk))) if trk[i]]
        if len(seg) < 2: continue
        onf = float(on[seg].mean()); vv = float(vis[seg].mean())
        # whole-lock frames in this recording (rows r0..r1+1 with trk) for cost accounting
        allr = [i for i in range(r0, min(r1 + 2, len(trk))) if trk[i]]
        locks.append(dict(t=t, L=L, r0=r0, n=len(fs), p=fs[0]['p'], tr0=fs[0]['tr'], ok=onf >= 0.5, vis=vv,
                          on_all=int(on[allr].sum()), vw_all=int((vis[allr] & ~on[allr]).sum()),
                          trusted=max(x['tr'] for x in fs), W=fs[:16]))
print(f'{suf}: locks {len(locks)} correct {sum(l["ok"] for l in locks)} wrong {sum(not l["ok"] for l in locks)}; '
      f'trusted wrong {sum((not l["ok"]) and l["trusted"] for l in locks)} (vw frames {sum(l["vw_all"] for l in locks if (not l["ok"]) and l["trusted"])}), '
      f'trusted correct {sum(l["ok"] and l["trusted"] for l in locks)} (on frames {sum(l["on_all"] for l in locks if l["ok"] and l["trusted"])})')
out = {}
for nw in (3, 7, 15):
    sv = [l for l in locks if l['trusted'] and l['n'] >= nw]
    lost_ok = [l for l in locks if l['trusted'] and l['ok'] and l['n'] < nw]
    for l in sv: l[f'c{nw}'] = comps(l['W'][:nw], nw)
    P = [l for l in sv if l['ok']]; N = [l for l in sv if not l['ok']]
    a = {k: round(auc([l[f'c{nw}'][k] for l in P], [l[f'c{nw}'][k] for l in N]), 3) for k in ('fe', 'fw', 'st', 'tv', 'Z', 'ih', 'emed', 'wmean', 'trv')}
    print(f'NW={nw:2d}: surviving trusted locks ok {len(P)} wrong {len(N)} (wrong vw {sum(l["vw_all"] for l in N)}); trusted-ok shorter than NW {len(lost_ok)} '
          f'(on frames {sum(l["on_all"] for l in lost_ok)}) AUC ' + ' '.join(f'{k}={v}' for k, v in a.items()))
    rows = []
    for zt in (1.5, 2.0, 2.5, 3.0):
        kp = [l for l in P if l[f'c{nw}']['Z'] < zt]; kn = [l for l in N if l[f'c{nw}']['Z'] < zt]
        rows.append(dict(zt=zt, ok_rej=len(kp), ok_rej_on=sum(l['on_all'] for l in kp), wr_rej=len(kn), wr_rej_vw=sum(l['vw_all'] for l in kn)))
    print('   Z<ZT rejects: ' + '; '.join(f"ZT {r['zt']}: ok {r['ok_rej']} ({r['ok_rej_on']} on) wrong {r['wr_rej']} ({r['wr_rej_vw']} vw)" for r in rows))
    out[nw] = dict(auc=a, rows=rows)
json.dump(dict(out=out, locks=[{k: v for k, v in l.items() if k != 'W'} for l in locks]), open(f'{O}/anal14_{suf}.json', 'w'))

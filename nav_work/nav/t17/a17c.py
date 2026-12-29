"""t17/a17c.py SUF: T17 feature log (out/REC.f17_SUF.jsonl) vs truth (frames_REC_rp_SUF_v.npz): chain offers, memory
relocks, holds. Lock label = on-target share of its first 30 tracked frames >= 0.5; frames = its tracked frames."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t17'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
suf = sys.argv[1]
def auc(p, n):
    p = np.asarray([x for x in p if x is not None], float); n = np.asarray([x for x in n if x is not None], float)
    if len(p) == 0 or len(n) == 0: return float('nan')
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
CH, ME, HO = [], [], []
for r in RECS:
    Z = np.load(f'{N}/frames_{r}_rp_{suf}_v.npz'); trk, on, vis = Z['trk'], Z['on'], Z['vis']; n = len(trk)
    F = [json.loads(l) for l in open(f'{N}/out/{r}.f17_rp_{suf}.jsonl')]
    for x in F:
        i = x['r']
        if i >= n: continue
        if x['h']: HO.append((x['hs'], bool(on[i]), bool(vis[i]))); continue
        if x['nl'] and x['fk'] in ('chain', 'mem'):
            j = i
            while j < n and trk[j] and (j == i or True) and j - i < 2000: j += 1
            f = np.arange(i, j); f30 = f[:30]
            y = float(on[f30].mean()) >= 0.5 if len(f30) else False
            rec = dict(y=y, inv=float(vis[f30].mean()) < 0.5 if len(f30) else True, nf=len(f), wf=int((~on[f]).sum()), rf=int(on[f].sum()))
            if x['fk'] == 'chain' and x['ch']: CH.append({**rec, **x['ch'], 'g': x['g']})
            if x['fk'] == 'mem' and x['me']: ME.append({**rec, **x['me']})
def rep(name, L, keys):
    P_ = [c for c in L if c['y']]; Q = [c for c in L if not c['y']]
    print(f"{name}: offers {len(L)} right {len(P_)} wrong {len(Q)} (inv {sum(c['inv'] for c in Q)}) frames right-locks {sum(c['nf'] for c in P_)} wrong-locks {sum(c['nf'] for c in Q)}")
    print('  AUC ' + ' '.join(f"{k} {auc([k(c) if callable(k) else c[k] for c in P_], [k(c) if callable(k) else c[k] for c in Q]):.2f}" for k in keys if not callable(k)))
    return P_, Q
P_, Q = rep('CHAIN', CH, ['z', 'hits', 'trv', 'ns', 'area', 'n', 'g'])
for i, nm in enumerate(('fs', 'fw', 'st', 'fr')):
    print(f'  comp {nm} AUC {auc([c["c"][i] for c in P_], [c["c"][i] for c in Q]):.2f}')
for zc in (1.5, 2.0, 2.25, 2.5, 2.75, 3.0):
    cut = [c for c in CH if c['z'] < zc]
    print(f'  ZC {zc}: cut offers right {sum(c["y"] for c in cut)} wrong {sum(not c["y"] for c in cut)}; on-frames lost {sum(c["rf"] for c in cut)} off-frames removed {sum(c["wf"] for c in cut)}')
P_, Q = rep('MEM', ME, ['ov', 's', 'd', 'dt', 'vs', 'e'])
for c in ME: c['dn'] = c['d'] / (c['rad'] + 10)
print(f"  dn AUC(low=right) {auc([-c['dn'] for c in P_], [-c['dn'] for c in Q]):.2f}  d AUC(low=right) {auc([-c['d'] for c in P_], [-c['d'] for c in Q]):.2f}  dt(low=right) {auc([-c['dt'] for c in P_], [-c['dt'] for c in Q]):.2f}")
for r0, vr, tt in ((20, 1, 150), (20, 2, 150), (40, 1, 150), (20, 1, 60), (30, 2, 90), (10, 0.5, 150)):
    ok = [c for c in ME if c['d'] <= r0 + vr * c['dt'] + c['rad'] and c['dt'] <= tt]
    bad = [c for c in ME if c not in ok]
    print(f'  R0 {r0} VR {vr} TT {tt}: consistent right {sum(c["y"] for c in ok)} wrong {sum(not c["y"] for c in ok)} | inconsistent right {sum(c["y"] for c in bad)} wrong {sum(not c["y"] for c in bad)} (on {sum(c["rf"] for c in bad)} off {sum(c["wf"] for c in bad)})')
hs_on = [h[0] for h in HO if h[1]]; hs_off = [h[0] for h in HO if not h[1]]
print(f"HOLD frames {len(HO)} on {len(hs_on)} off {len(hs_off)} (inv {sum(1 for h in HO if not h[1] and not h[2])}); hs None on {sum(x is None for x in hs_on)} off {sum(x is None for x in hs_off)}; hs AUC {auc(hs_on, hs_off):.2f}")
for ms in (0.5, 1.0, 1.5, 2.0):
    print(f'  hs >= {ms}: on kept {sum(1 for x in hs_on if x is not None and x >= ms)} off kept {sum(1 for x in hs_off if x is not None and x >= ms)} (net frames with hs)')

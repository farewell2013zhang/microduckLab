"""t43b/dbg43b.py TAG I [I ...] [VARIANT k:v;..]: print em43 lags and rel43b evidence for single frames (twin, sensor pose)."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t43'); sys.path.insert(0, f'{N}/t43b')
import emo43, gate43 as G, rel43b as RL
tag = sys.argv[1]; fr = [int(a) for a in sys.argv[2:] if a.isdigit()]; kv = [a for a in sys.argv[2:] if not a.isdigit()]
p = dict(RL.RP)
for x in (kv[0].split(';') if kv else []):
    k, v = x.split(':'); p[k] = type(RL.RP[k])(float(v))
PE = dict(G.P_DEF); PE.update(MF=0.2, NMIN=3, LAGREE=1, NBG=20)
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
rows = [json.loads(l) for l in open(f'{N}/t43b/out/{tag}.trk_rp_lg.jsonl')]
z = np.load(f'{N}/t43b/out/{tag}.emask_lg.npz'); masks = dict(zip(z['i'].tolist(), z['m']))
lb = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz'); on = lb['on']
rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); R, C, st = rs['Rr_cv'], rs['Cr'], rs['sim_t']
for i in fr:
    E = RL.RelMotion(K)
    for j in range(i - 16, i + 1):
        rgb = cv2.cvtColor(cv2.imread(f'{N}/t9/runs/{tag}_frames/{j:06d}.jpg'), cv2.COLOR_BGR2RGB)
        E.push(rgb, st[j], False, R[j].T @ R[j - 1], R[j].T @ (C[j - 1] - C[j]))
        if j < i: E.commit()
    bb = rows[i]['bb']; Rw = R[i]; fd = E.foot_depth(0.5 * (bb[0] + bb[2]), bb[3], Rw.T @ np.array([0, 0, -1.0]), float(C[i][2]))
    zmin = max(0.25, 0.7 * fd) if fd is not None else 0.5
    om = np.unpackbits(masks[i])[:57600].reshape(320, 180).astype(bool)
    ev = E.evidence(om, zmin); ve = G.verdict(dict(ev=ev, fd=fd), PE)
    evr = E.evidence_rel(om, zmin, p); vr = RL.verdict_rel(evr, fd, p)
    print(f'--- {tag} f{i} on={on[i]} w={E.w:.1f} fd={fd} bb={bb} em43={ve} rel={vr}')
    for L, x in zip(emo43.LAGS, ev['lags'] or []): print('  em', L, None if x is None else dict(zip(emo43.LOGF, x)))
    for L, x in zip(p['RLAGS'], evr.get('lags') or []): print('  rel', L, x)
    print('  cons', evr.get('cons'), 'nc', evr.get('nc'), 'nr', evr.get('nr'))

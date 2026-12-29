"""t49/diagf49.py K: tune-only diagnosis of SMALL / FAR targets (dist >= 1.5 m or mask < 1500 half px; MISS+FOUND dev segments):
per frame (every 2nd) where the stage fails: textured px in the truth mask, mover px (z >= Z0), max z, regions, bodies, and the smooth
trajectory fit of the TRUTH mask used as the body (is the motion itself significant?). Worker K of 2. Prints a compact table."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref49 as R9, core49 as C, eval49 as E, devset48 as DS, render44 as R4
E.apply(dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=1, BORDER=1), CX=dict(CHAIN=1), PS=dict()))
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
K = int(sys.argv[1]); clips = {}; Ss = {}; i = 0
for kind, tag, a, b in DS.sets():
    if kind not in ('MISS', 'FOUND'): continue
    if tag not in clips: clips[tag] = M.Clip(tag); Ss[tag] = dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
    clip = clips[tag]; Z = clip.Z; fm = (a + b) // 2
    if not (Z['dist'][fm] >= 1.5 or 40 <= Z['npx'][fm] < 1500): continue
    i += 1
    if i % 2 != K: continue
    print(f'## {kind} {tag[-4:]} {a}-{b} dist {Z["dist"][fm]:.2f} speed {Z["tspeed"][fm]:.2f}', flush=True)
    for f in range(a, b + 1, 2):
        tm = R4.mask_of(Ss[tag], f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
        tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
        if tmh.sum() < 10: print(f'  {f}: truth {tmh.sum()} px'); continue
        F = C.build_F(clip, f, None, False)
        tx = int((tmh & F['tex']).sum()); mvn = int((tmh & F['mv']).sum()); zmax = float(F['zbest'][tmh & F['tex']].max()) if tx else 0
        vf = {int(F['lag'][j]): round(float(F['V'][j][tmh & F['tex']].mean()), 2) for j in range(len(F['lag'])) if F['lag'][j] in (8, 16, 30, -16)} if tx else {}
        rg = [(g['npx'], 'R') for g in F['regs'] if (g['mask'] & tmh).sum() > 0] + [(g['npx'], 'c') for g in F['cand'] if (g['mask'] & tmh).sum() > 0]
        bl, _, _ = R9.frame_bodies(F)
        bo = [(int(Q.iou(x['body'], tmh) * 100), 'S' if x['strict'] else ''.join(k[0] for k, v in x['tests'].items() if v is False)) for x in bl if (x['body'] & tmh).sum() > 0]
        s = R9.rel_series_se(F, tmh)
        tj = R9.smooth_fit(*s) if s is not None else None
        ts = f"g{tj['g']:.1f} z{tj['z']:.1f} chi{tj['chi2r']:.1f} n{tj['n']}" if tj else 'none'
        print(f'  {f}: truth {int(tmh.sum())} tex {tx} mv {mvn} zmax {zmax:.1f} valid {vf} regs {rg[:3]} bodies {bo[:3]} TRUTH-traj {ts}', flush=True)

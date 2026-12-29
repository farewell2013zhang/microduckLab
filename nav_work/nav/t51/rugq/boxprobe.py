"""t51/rugq/boxprobe.py: near box s233 2348-2357 has no candidate body: motion-region seeds on the box, their fit, and the zone filling."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref51 as R9, core51 as C, eval51 as E, render44 as R4, lk51 as LK
tag = 't42v_l_s233'; clip = M.Clip(tag); Z = clip.Z; H, W = 320, 180
S = E.truth_npz(tag) if hasattr(E, 'truth_npz') else dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
K9 = np.ones((9, 9), np.uint8)
for f in [int(a) for a in sys.argv[1:]]:
    F = C.build_F(clip, f, None, store=False); lab, edge = Q.zones(F)
    tm = LK.truth_half(S, Z, f, R4).astype(bool); d9 = cv2.dilate(tm.astype(np.uint8), K9) > 0
    ob = d9 & ~(cv2.erode(tm.astype(np.uint8), K9) > 0)            # box outline band
    tex = F['tex']; z = F['zbest']; mv = F['mv']
    print(f"f{f} box {tm.sum()}px | outline band tex {int((ob & tex).sum())}, with z>=Z0 (moving px) {int((ob & mv).sum())} | lags {F['lag'].min()}..{F['lag'].max()} valid-lag share on box outline {F['V'][:, ob & tex].mean():.2f} vs bg {F['V'][:, ~d9 & tex].mean():.2f}")
    print(f"   sig per lag {np.round(F['sig'], 2).tolist()}")
    for kind in ('regs', 'cand'):
        for g in F[kind]:
            m = g['mask']; inn = (m & d9).sum() / m.sum()
            ft = g['fit']
            print(f"   {kind} seed npx{g['npx']} mask {m.sum()} in-box {inn:.2f} fit z{ft['z']:.1f} g{ft['g']:.1f} grel{ft.get('grel', -1):.1f} win{ft['win']} v{np.round(ft['v'], 1).tolist()} zoom{ft['zoom']:.1f}")
            if inn < 0.3: continue
            body, info = R9.fill_body50(F, lab, edge, m, ft)
            print(f"      fill -> {'None' if body is None else int(body.sum())}; zones (id, area, with, against, ok): {sorted(info or [], key=lambda t: -t[1])[:8]}")
            zb = [(int(q), int((lab == q).sum()), round(float((lab == q)[tm].sum() / (lab == q).sum()), 2)) for q in np.unique(lab[tm]) if q and (lab == q)[tm].sum() > 200]
            print(f"      big zones on the box (id, area, share in box): {zb}")
    sys.stdout.flush()

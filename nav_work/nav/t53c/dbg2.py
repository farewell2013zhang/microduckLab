import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53c'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, eval51 as E, ref46 as M, ref51 as R9, core51 as C, con53 as K, render44 as R4, lk51 as LK
tag = sys.argv[1]; clip = M.Clip(tag); C.SCACHE = None; S = dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
for f in range(int(sys.argv[2]), int(sys.argv[3]) + 1, int(sys.argv[4])):
    F = C.build_F(clip, f, None, False); CM = K.maps(clip, F); tmh = LK.truth_half(S, clip.Z, f, R4)
    if tmh.sum() < 40: print(f, 'no truth'); continue
    mv, info = K.body_test(F, CM, tmh)
    print(f, 'sp %.2f yaw %.0f' % (clip.Z['tspeed'][f], clip.Z['yawr'][f]), 'truth', int(tmh.sum()), 'MOVING' if mv else 'bg', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}, flush=True)

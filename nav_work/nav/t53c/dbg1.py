import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53c'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, eval51 as E, ref46 as M, ref51 as R9, core51 as C, con53 as K
tag = sys.argv[1]; clip = M.Clip(tag); C.SCACHE = None
for f in map(int, sys.argv[2:]):
    F = C.build_F(clip, f, None, False); CM = K.maps(clip, F); bl, lab, edge = R9.frame_bodies(F)
    for bb in bl:
        if bb['strict'] or True: print(f, bb['area'], K.body_test(F, CM, bb['body'], log=print)[1].get('why'))

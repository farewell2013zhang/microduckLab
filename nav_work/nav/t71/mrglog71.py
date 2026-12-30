"""t71/mrglog71.py SET TAG...: runs t70/hold70.py main() unchanged, but records every MRG split (merge_split info['rem'] non-empty) and merge:
env MRGLOG=file.pkl gets a list of dict(tag, g, before (packed), after (packed), rem, add). Output pkls identical to plain hold70."""
import sys, os, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t70')
import numpy as np
import hold70 as HO
T7 = HO.T7; _orig = T7.merge_split; REC = []
def wrapped(clip, g, mo, v, excl, hist):
    res, info = _orig(clip, g, mo, v, excl, hist)
    if info and (info['rem'] or info['add']):
        REC.append(dict(tag=clip.tag, g=int(g), before=np.packbits(mo.ravel()), after=np.packbits(res.ravel()), rem=list(info['rem']), add=list(info['add'])))
    return res, info
T7.merge_split = wrapped
HO.main()
pickle.dump(REC, open(os.environ['MRGLOG'], 'wb'))
print('mrglog', len(REC), 'events', sum(1 for r in REC if r['rem']), 'splits', flush=True)

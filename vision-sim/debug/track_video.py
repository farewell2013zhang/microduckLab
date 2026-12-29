import sys,json; sys.path.insert(0,'.')
import numpy as np,cv2,heldout as H,track_sim as T,tracker as K
from pathlib import Path
T.OUT=Path('samples/tracked')
areas=[]
up=K.MotionTracker.update
def u(self,*a,**k):
    r=up(self,*a,**k); areas.append(int(self.object_mask.sum()) if self.object_mask is not None and r.u is not None else 0); return r
K.MotionTracker.update=u; T.MotionTracker.update=u
ims=[]
for w,s in (('pulsing_light_wood',301),('walker_on_tile',300),('wood_fast',300),('carpet_rolling',300),('plain_crossing',301),('wood_circle',300)):
    areas.clear(); r=H.run_world(w,s,True)
    q=[json.loads(l) for l in open(f'samples/tracked/{w}_s{s}.jsonl')]
    bad=[x for x in q if x['mask_extra'] is not None and x['mask_extra']>.3]
    print(w,s,'lock',r['locked_pct'],'outl',r['well_outlined_pct'],'wrong',r['wrong_frames'],'bad outline frames',len(bad),'of',sum(x['mask_extra'] is not None for x in q),'max area',max(areas),'ms',r['tracker_ms_median'],{k:v for k,v in r['drops'].items() if k in('by_region','lost','relearned')},flush=True)

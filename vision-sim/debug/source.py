import sys; sys.path.insert(0,'.')
import numpy as np,heldout as H,track_sim as T,tracker as K
from pathlib import Path
T.OUT=Path('/private/tmp/audit_smoke')
src={}
for name in ('_find_lost','_start','_track','_find_by_looks'):
    def wrap(name=name,f=getattr(K.MotionTracker,name)):
        def g(self,*a,**k):
            b=None if self.object_mask is None else id(self.object_mask)
            r=f(self,*a,**k)
            if self.object_mask is not None and id(self.object_mask)!=b: src['last']=name
            return r
        return g
    setattr(K.MotionTracker,name,wrap())
log=[]
up=K.MotionTracker.update
def u(self,*a,**k):
    src['last']=None; r=up(self,*a,**k)
    if r.u is not None and self.object_mask is not None:
        log.append((len(log),src['last'],int(self.object_mask.sum()),round(self.recent_look.area),round(self.first_look.area),round(r.score,2)))
    else: log.append((len(log),None,0,0,0,0))
    return r
K.MotionTracker.update=u; T.MotionTracker.update=u
for w,s in (('pulsing_light_wood',301),('walker_on_tile',300)):
    log.clear(); H.run_world(w,s,False)
    big=[e for e in log if e[2]>8000]; print(w,'big frames',len(big),'by',{k:sum(1 for e in big if e[1]==k) for k in {e[1] for e in big}})
    print(' first big',big[:3]); print(' before',log[big[0][0]-3:big[0][0]] if big else None)

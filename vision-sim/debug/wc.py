import sys,json; sys.path.insert(0,'.')
import numpy as np,cv2,heldout as H,track_sim as T,tracker as K
from pathlib import Path
T.OUT=Path('/private/tmp/audit_smoke')
log=[]
L=K.MotionTracker._lock_on_region
def lk(self,rgb):
    r=L(self,rgb)
    if r is not None: log.append(('lock',int(self.object_mask.sum()),round(self.recent_look.area),[ (int(x['new'].area),round(x['total'],2),round(x['all'],2),round(x['object'],2),round(x['move'],1)) for x in self.edge_regions]))
    return r
K.MotionTracker._lock_on_region=lk
F=K.MotionTracker._follow_region
n=[0]
def fr(self,rgb,pu,pv,cu,cv_,reach):
    n[0]+=1
    if n[0]%25==0:
        info=[]
        for r in self.edge_regions:
            p=r['new']; x,y,w,h=p.box; seen=K.look_of(rgb[y:y+h,x:x+w],p.mask.astype(np.uint8)); a=float(np.hypot(p.u-pu,p.v-pv))
            info.append((int(p.area),round(a),round(self._score(seen,a,reach,False),2),K.likeness(seen,self.recent_look),round(r['object'],2)))
        log.append(('follow',n[0],'memory',round(self.recent_look.area),round(self.first_look.area),'reach',round(reach),info))
    return F(self,rgb,pu,pv,cu,cv_,reach)
K.MotionTracker._follow_region=fr
r=H.run_world('wood_circle',300,False); print(r['locked_pct'],r['well_outlined_pct'],r['drops'])
for e in log[:9]: print(str(e)[:210])

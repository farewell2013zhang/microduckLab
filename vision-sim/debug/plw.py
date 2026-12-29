import sys,json; sys.path.insert(0,'.')
import numpy as np,heldout as H,track_sim as T,tracker as K
from pathlib import Path
T.OUT=Path('/private/tmp/audit_smoke')
ev=[]
S=K.MotionTracker._sees_more_of_it
def sm(self,region,u,v):
    r=S(self,region,u,v)
    if r: ev.append(('saw_more',len(fr),int(region['new'].area),round(self.recent_look.area),np.round(region['flow'],1).tolist(),np.round(self.vel,1).tolist(),round(region['rim'],2),round(region['object'],2)))
    return r
K.MotionTracker._sees_more_of_it=sm
fr=[]
up=K.MotionTracker.update
def u(self,*a,**k):
    r=up(self,*a,**k); fr.append((r.state,0 if self.recent_look is None else round(self.recent_look.area),0 if self.first_look is None else round(self.first_look.area),dict(self.drops))); return r
K.MotionTracker.update=u; T.MotionTracker.update=u
r=H.run_world('pulsing_light_wood',301,False); print(r['locked_pct'],r['drops'])
print(ev[:8])
for i in (22,30,60,74,80,90,110,140): print(i,round(i/15,1),fr[i][:3])
q=[json.loads(l) for l in open('/private/tmp/audit_smoke/pulsing_light_wood_s301.jsonl')]
print([(a['t'],c['state'],c['visible']) for a,c in zip(q,q[1:]) if a['state']!=c['state']][:10])

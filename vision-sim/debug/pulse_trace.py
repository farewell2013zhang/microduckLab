import sys,json; sys.path.insert(0,'.')
import numpy as np,cv2,heldout as H,track_sim as T,tracker as K
from pathlib import Path
T.OUT=Path('runs_check')
src={}
for name in ('_find_lost','_start','_track'):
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
    log.append(dict(src=src['last'],area=0 if self.object_mask is None or r.u is None else int(self.object_mask.sum()),recent=0 if self.recent_look is None else round(self.recent_look.area),first=0 if self.first_look is None else round(self.first_look.area)))
    return r
K.MotionTracker.update=u; T.MotionTracker.update=u
H.run_world('pulsing_light_wood',301,True)
q=[json.loads(l) for l in open('runs_check/pulsing_light_wood_s301.jsonl')]
print('object true pixels approx from cover/extra')
rows=[]
for i,(x,l) in enumerate(zip(q,log)):
    e,c=x['mask_extra'],x['mask_cover']
    true=None
    if e is not None and c and c>0: true=round(l['area']*(1-e)/c)
    rows.append((x['t'],l['src'],l['area'],true,e,c,l['recent'],l['first']))
bad=[r for r in rows if r[4] is not None and r[4]>.3]
print('frames with outline >30% not object',len(bad),'of',sum(r[4] is not None for r in rows))
print('runs of bad',[r[0] for r in bad][:40])
for r in bad[:12:2]+bad[-6::2]: print(r)
print('first look area',rows[-1][-1])
c=cv2.VideoCapture('runs_check/pulsing_light_wood_s301.mp4'); idx=[21,73,79,86,120]; ims=[]
for i in range(max(idx)+1):
    ok,f=c.read()
    if i in idx: ims.append(cv2.resize(f,(216,384)))
cv2.imwrite('debug/pulse.png',cv2.hconcat(ims))

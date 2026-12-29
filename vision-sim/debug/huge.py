import sys,json; sys.path.insert(0,'.')
import numpy as np,track_sim as T,tracker as K
log=[]
wo=K.MotionTracker._whole_object
def w(self,rgb,col,x0,y0,x1,y1):
    r=wo(self,rgb,col,x0,y0,x1,y1); log.append(dict(f=None,color_area=int(col.sum()),whole=None if r is None else int(r[0].sum()),recent=round(self.recent_look.area))); return r
K.MotionTracker._whole_object=w
st=K.MotionTracker._start
def s(self,rgb,u,v,vel=None,resemble=False):
    b=self.recent_look.area if self.recent_look else 0; r=st(self,rgb,u,v,vel,resemble)
    if r.state=='track': log.append(dict(start=True,area=int(self.object_mask.sum()),half=self.half,resemble=resemble,before=round(b)))
    return r
K.MotionTracker._start=s
up=K.MotionTracker.update; n=[0]
def u(self,*a,**k):
    n[0]+=1; L=len(log); r=up(self,*a,**k)
    for e in log[L:]: e['f']=n[0]
    return r
K.MotionTracker.update=u; T.MotionTracker.update=u
r=T.run('low_contrast',15,100,False,T.build_model(T.TARGET_RGBA['low_contrast']),v2=True,stem='lc')
print({k:r[k] for k in('locked_pct','well_outlined_pct','wrong_frames','drops')})
q=[json.loads(l) for l in open('runs/lc.jsonl')]
huge=[x for x in q if x['mask_extra'] and x['mask_extra']>.5]
print('huge frames t',[x['t'] for x in huge[:6]],'...',len(huge))
print('starts',[e for e in log if e.get('start')][:8])
big=[e for e in log if 'color_area' in e and (e['color_area']>6000 or (e['whole'] or 0)>6000)]
print('big follow',len(big),big[:6])
print('sample',[e for e in log if 'color_area' in e][40:46])

import sys,json; sys.path.insert(0,'.')
import numpy as np,cv2,heldout as H,track_sim as T,tracker as K
from pathlib import Path
T.OUT=Path('runs_check'); T.OUT.mkdir(exist_ok=True)
areas=[]
up=K.MotionTracker.update
def u(self,*a,**k):
    r=up(self,*a,**k)
    areas.append(int(self.object_mask.sum()) if self.object_mask is not None and r.u is not None else 0); return r
K.MotionTracker.update=u; T.MotionTracker.update=u
ims=[]
def show(name,video):
    a=np.array(areas); i=int(a.argmax()); c=cv2.VideoCapture(video)
    for k in range(i+1): ok,f=c.read()
    print(name,'max area',a.max(),'frames over 8000:',(a>8000).sum(),'over 20000:',(a>20000).sum()); cv2.putText(f,name[:20],(8,620),0,.5,(0,255,255),1); ims.append(cv2.resize(f,(216,384)))
for n,s in (('low_contrast',100),('fast',101),('rolling',100)):
    areas.clear(); r=T.run(n,15,s,True,T.build_model(T.TARGET_RGBA.get(n,T.RED)),v2=True,stem=f'{n}_{s}'); print(n,s,'lock',r['locked_pct'],'outl',r['well_outlined_pct'],'wrong',r['wrong_frames'],r['drops']); show(f'{n}_{s}',f'runs_check/{n}_{s}.mp4')
for w,s in (('pulsing_light_wood',301),('walker_on_tile',300),('carpet_rolling',300),('wood_circle',300)):
    areas.clear(); r=H.run_world(w,s,True); print(w,s,'lock',r['locked_pct'],'outl',r['well_outlined_pct'],'wrong',r['wrong_frames'],r['drops']); show(f'{w}_{s}',f'runs_check/{w}_s{s}.mp4')
cv2.imwrite('debug/maxarea.png',cv2.hconcat(ims))

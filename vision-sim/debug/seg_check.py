import sys; sys.path.insert(0,'.')
import numpy as np,cv2,track_sim as T,tracker as K
rows=[];keep={}
orig=K.MotionTracker.update
def wrap(self,rgb,*a,**k):
    was=self.tracking; old_area=self.area
    r=orig(self,rgb,*a,**k); i=len(rows)
    if self.object_mask is not None and r.state=='track' and r.u is not None:
        m=self.object_mask>0; red=(rgb[...,0].astype(int)>rgb[...,1].astype(int)+40)&(rgb[...,0].astype(int)>rgb[...,2].astype(int)+40)
        red=cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
        inter=(m&red).sum(); bad=(m&~red).sum(); rows.append((i/15,'start' if not was else 'track',int(m.sum()),int(red.sum()),round(bad/max(1,m.sum()),2),round(inter/max(1,red.sum()),2),round(r.score,2),r.half_size))
        keep[len(rows)-1]=(rgb.copy(),m.copy())
    else: rows.append((i/15,r.state,0,0,None,None,round(r.score,2),0))
    return r
K.MotionTracker.update=wrap; T.MotionTracker.update=wrap
x=T.run('approach',15,0,False,T.build_model(T.RED),v2=True)
print({k:x[k] for k in('locked_pct','wrong_frames','tracked_frames','drops')})
v=[r for r in rows if r[4] is not None]
print('frames',len(v),'median extra frac',np.median([r[4] for r in v]),'p90',np.percentile([r[4] for r in v],90),'median ball covered',np.median([r[5] for r in v]))
print('starts',[r for r in rows if r[1]=='start'])
bad=sorted([i for i,r in enumerate(rows) if r[4] is not None],key=lambda i:-rows[i][4])
print('worst',[rows[i] for i in bad[:6]])
ev=[(round(r[0],2),r[4],r[5],r[2]) for r in rows[::10] if r[4] is not None]; print(ev)
ims=[]
for i in sorted(bad[:1]+bad[10:12]+bad[25:27]):
    rgb,m=keep[i]; o=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); o[m]=(0.5*o[m]+0.5*np.array([0,255,0])).astype(np.uint8)
    o=cv2.rotate(o,cv2.ROTATE_90_CLOCKWISE); cv2.putText(o,f"t={rows[i][0]:.1f} extra={rows[i][4]}",(6,20),0,.5,(255,255,255),1); ims.append(o)
if ims: cv2.imwrite('debug/seg.png',cv2.hconcat(ims))

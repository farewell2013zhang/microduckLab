import sys; sys.path.insert(0,'.')
import numpy as np, torch, cv2
from train_motion import MotionNet, load
c=torch.load('models/motion_v1/best.pt',weights_only=False); n=MotionNet(width=c['width']); n.load_state_dict(c['state']); n.eval()
x,y=load('data/val.npz')
with torch.no_grad(): p=torch.cat([torch.sigmoid(n(x[i:i+32].float()/255)) for i in range(0,len(x),32)])
pix=(p>.5)
# reflection test: predicted pixels outside truth that sit just below the object after rotation
fp=(pix&~(y>0)).sum().item(); tp=(pix&(y>0)).sum().item(); print('tp px',tp,'fp px',fp,'truth px',(y>0).sum().item())
idx=[i for i in range(0,len(y),1) if y[i].any()]; rng=np.random.default_rng(0); pick=list(rng.choice(idx,4,replace=False))+list(rng.choice([i for i in range(len(y)) if not y[i].any()],2,replace=False))
rows=[]
for i in pick:
    c0=cv2.cvtColor(x[i,4:7].permute(1,2,0).numpy(),cv2.COLOR_RGB2BGR)
    t=c0.copy(); t[y[i,0].numpy()>0]=(0,255,0)
    q=c0.copy(); q[pix[i,0].numpy()]=(0,0,255)
    rows.append(cv2.hconcat([cv2.rotate(a,cv2.ROTATE_90_CLOCKWISE) for a in (c0,t,q)]))
cv2.imwrite('debug/pred.png',cv2.resize(cv2.vconcat([cv2.hconcat(rows[:3]),cv2.hconcat(rows[3:])]),None,fx=1.0,fy=1.0))
t=__import__('time').time()
with torch.no_grad():
    for _ in range(20): n(x[:1].float()/255)
print('cpu ms M1',(__import__('time').time()-t)/20*1000)

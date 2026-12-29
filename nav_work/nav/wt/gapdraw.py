"""gapdraw.py RUN.jsonl OUT.png: doorway region x 0.3-1.5, y -0.3-1.2 at 1 cm/px: truth occ grey, every ToF hit put
in with the TRUE pose as a dot (red if > 7.5 cm from a true wall, blue otherwise), floor points light green; 5 cm grid
cells the SLAM rule calls obstacle outlined black."""
import json, sys, math, numpy as np, cv2
sys.path.insert(0, sys.path[0]); from truemap import *
f,out=sys.argv[1],sys.argv[2]; xa,xb,ya,yb=0.3,1.5,-0.3,1.2; px=0.01; S=3
W=int((xb-xa)/px)*S; Hh=int((yb-ya)/px)*S
img=np.full((Hh,W,3),255,np.uint8)
X,Y=np.meshgrid(xa+(np.arange(W)+.5)*px/S, yb-(np.arange(Hh)+.5)*px/S)
img[occ[((Y-ty0)/tr).astype(int),((X-tx0)/tr).astype(int)]>0]=(150,150,150)
Hc,Fc,_=run_map(f)
def P(x,y): return int((x-xa)/px*S), int((yb-y)/px*S)
for l in open(f):
    if not l.startswith('{"d_odom'): continue
    d=json.loads(l); m=d.get('mcl')
    if not m: continue
    x,y,th=d['truth']; c,s=math.cos(th),math.sin(th)
    for p in m['zf']:
        wx,wy=x+c*p[0]-s*p[1],y+s*p[0]+c*p[1]
        if xa<wx<xb and ya<wy<yb: cv2.circle(img,P(wx,wy),1,(150,230,150),-1)
for l in open(f):
    if not l.startswith('{"d_odom'): continue
    d=json.loads(l); m=d.get('mcl')
    if not m: continue
    x,y,th=d['truth']; c,s=math.cos(th),math.sin(th)
    for p in m['zh']:
        wx,wy=x+c*p[0]-s*p[1],y+s*p[0]+c*p[1]
        if xa<wx<xb and ya<wy<yb: cv2.circle(img,P(wx,wy),1,(0,0,230) if tdist(wx,wy)>0.075 else (230,80,0),-1)
ob=(Hc>=2)&(2*Hc>=Fc)
for j,i in zip(*np.where(ob)):
    x0_,y0_=X0+i*R,X0+j*R
    if xa<=x0_<xb and ya<=y0_<yb: cv2.rectangle(img,P(x0_,y0_+R),P(x0_+R,y0_),(0,0,0),1)
for gx in np.arange(0.5,1.5,0.5): cv2.line(img,P(gx,ya),P(gx,yb),(255,150,0),1)
for gy in np.arange(0,1.2,0.5): cv2.line(img,P(xa,gy),P(xb,gy),(255,150,0),1)
cv2.putText(img,f.split('/')[-1],(5,20),0,0.7,(0,0,0),2); cv2.imwrite(out,img)

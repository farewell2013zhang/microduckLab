"""door_zoom.py RUN xa xb ya yb OUT.png: final SLAM map put into the world with RUN.h2w, over the truth, zoomed.
truth occ dark grey; map obstacle green (<=7.5 cm from truth) / red; map floor white; unknown light grey;
cells inside 0.13 m of a map obstacle (route inflation, + half cell) pink tint; true path black; 0.5 m grid lines."""
import json, sys, numpy as np, cv2
from pathlib import Path
def edt(m):  # distance (cells) to nearest False cell, via cv2
    return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
D = Path.home()/'MicroduckLab/vision-sim/debug/design_053'
T = np.load(D/'truth_map.npz'); occ=T['occ'].astype(bool); tr=float(T['res']); tx0=float(T['x0']); ty0=float(T['y0'])
run=sys.argv[1]; xa,xb,ya,yb=map(float,sys.argv[2:6]); out=sys.argv[6]
hx,hy,hd=map(float,open(run.replace('.jsonl','.h2w')).read().split(',')); c,s=np.cos(np.radians(hd)),np.sin(np.radians(hd))
b=open(run+'.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
dt=edt(~occ)*tr
px=float(sys.argv[7]) if len(sys.argv)>7 else 0.01; W=int((xb-xa)/px); H=int((yb-ya)/px)
img=np.full((H,W,3),255,np.uint8)
X,Y=np.meshgrid(xa+(np.arange(W)+.5)*px, yb-(np.arange(H)+.5)*px)
ti=((X-tx0)/tr).astype(int); tj=((Y-ty0)/tr).astype(int)
ok=(ti>=0)&(tj>=0)&(ti<occ.shape[1])&(tj<occ.shape[0])
# world -> map: inverse of h2w (map->world: w = R m + t)
mx=c*(X-hx)+s*(Y-hy); my=-s*(X-hx)+c*(Y-hy)
mi=np.floor((mx-h['x0'])/h['res']).astype(int); mj=np.floor((my-h['y0'])/h['res']).astype(int)
mok=(mi>=0)&(mj>=0)&(mi<h['w'])&(mj<h['h'])
cell=np.full(X.shape,3,np.uint8); cell[mok]=g[mj[mok],mi[mok]]
ob=(g==1)
dob=edt(~ob)*h['res']
dmap=np.full(X.shape,9.0); dmap[mok]=dob[mj[mok],mi[mok]]
img[cell==3]=(215,215,215)
img[(dmap<0.13+0.025)&(cell!=1)]=(200,190,255)
tocc=np.zeros(X.shape,bool); tocc[ok]=occ[tj[ok],ti[ok]]
img[tocc]=(90,90,90)
dtr=np.full(X.shape,9.0); dtr[ok]=dt[tj[ok],ti[ok]]
img[(cell==1)&(dtr<=0.075)]=(0,170,0)
img[(cell==1)&(dtr>0.075)]=(0,0,230)
img[cell==2]=(200,0,200)
pts=[json.loads(l)['truth'][:2] for l in open(run)]
for (x0_,y0_),(x1_,y1_) in zip(pts,pts[1:]):
    cv2.line(img,(int((x0_-xa)/px),int((yb-y0_)/px)),(int((x1_-xa)/px),int((yb-y1_)/px)),(0,0,0),1)
for gx in np.arange(np.ceil(xa*2)/2,xb,0.5):
    u=int((gx-xa)/px); cv2.line(img,(u,0),(u,H-1),(255,150,0),1); cv2.putText(img,f'{gx:.1f}',(u+2,12),0,0.35,(255,100,0),1)
for gy in np.arange(np.ceil(ya*2)/2,yb,0.5):
    v=int((yb-gy)/px); cv2.line(img,(0,v),(W-1,v),(255,150,0),1); cv2.putText(img,f'{gy:.1f}',(2,v-2),0,0.35,(255,100,0),1)
cv2.imwrite(out,img); print(out, img.shape)

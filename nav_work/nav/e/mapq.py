import json,sys,numpy as np,cv2
# mapq.py GRID H2W: own map vs truth map. Obstacle precision (cell within 5 cm of a true obstacle),
# true-wall-edge recall (true obstacle cells next to true floor with an own obstacle within 5 cm),
# obstacle clusters <=3 cells (false/real), floor coverage, reachable floor with 0.13 m inflation from the dock.
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ,drop,tr,tx0,ty0=T['occ'].astype(bool),T['drop'].astype(bool),float(T['res']),float(T['x0']),float(T['y0'])
b=open(sys.argv[1],'rb').read();nl=b.index(b'\n');h=json.loads(b[:nl]);g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
hx,hy,hd=[float(v) for v in open(sys.argv[2]).read().split(',')];c,s=np.cos(np.radians(hd)),np.sin(np.radians(hd))
def w(ii,jj):
    x=h['x0']+(ii+.5)*h['res'];y=h['y0']+(jj+.5)*h['res'];return hx+c*x-s*y,hy+s*x+c*y
dt=cv2.distanceTransform((~occ).astype(np.uint8),cv2.DIST_L2,5)*tr  # distance to true obstacle
def tdist(X,Y):
    i=np.clip(((X-tx0)/tr).astype(int),0,occ.shape[1]-1);j=np.clip(((Y-ty0)/tr).astype(int),0,occ.shape[0]-1);return dt[j,i]
jj,ii=np.where(g==1);X,Y=w(ii,jj);d=tdist(X,Y)
prec=(d<0.05).mean()
n,lab,st,_=cv2.connectedComponentsWithStats((g==1).astype(np.uint8),connectivity=8)
small=[k for k in range(1,n) if st[k,4]<=3]
fs=sum(1 for k in small if tdist(*w(*np.where(lab==k)[::-1])).min()>=0.05)
# recall: true edge cells
edge=occ & (cv2.dilate((~occ&~drop).astype(np.uint8),np.ones((3,3)))>0)
ej,ei=np.where(edge);EX,EY=tx0+(ei+.5)*tr,ty0+(ej+.5)*tr
inside=(EX>-3.95)&(EX<3.95)&(EY>-2.95)&(EY<2.95)
own=np.zeros((len(Y),2));own[:,0]=X;own[:,1]=Y
# own obstacle distance field in world: rasterise own obstacle cells onto truth grid
o=np.zeros_like(occ,np.uint8);oi=np.clip(((X-tx0)/tr).astype(int),0,occ.shape[1]-1);oj=np.clip(((Y-ty0)/tr).astype(int),0,occ.shape[0]-1);o[oj,oi]=1
od=cv2.distanceTransform((1-o).astype(np.uint8),cv2.DIST_L2,5)*tr
rec=(od[ej[inside],ei[inside]]<0.05+tr).mean()
fj,fi=np.where(g==0);FX,FY=w(fi,fj)
print(f"{sys.argv[1].split('/')[-1]:28s} obstacle cells {len(X):5d}  within 5 cm of truth {prec*100:4.1f}%  true wall edge covered {rec*100:4.1f}%  clusters<=3: {len(small)} ({fs} false)  floor cells {len(FX)}  floor on true obstacle {(tdist(FX,FY)==0).mean()*100:.1f}%")
big=[k for k in range(1,n) if st[k,4]>3]
fb=[k for k in big if np.median(tdist(*w(*np.where(lab==k)[::-1])))>=0.08]
print(f"    clusters >3 cells {len(big)}, mostly >= 8 cm from truth (false-ish) {len(fb)} ({sum(st[k,4] for k in fb)} cells); floor cells on true obstacle >= 5 cm deep {(dt[np.clip(((FY-ty0)/tr).astype(int),0,occ.shape[0]-1),np.clip(((FX-tx0)/tr).astype(int),0,occ.shape[1]-1)]==0).sum()}")

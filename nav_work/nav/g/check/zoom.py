# zoom.py RUN xmin xmax ymin ymax out.png [goal_lo goal_hi]: world-frame zoom: truth occ (dark grey), own final grid
# cells (floor white, obstacle red, drop magenta, unknown blue-ish), true path (black), explore targets (orange numbers),
# frontier targets/centroids listed at each goal in range (small green dots = centroid)
import json,sys,numpy as np,cv2
run,x0,x1,y0,y1,out=sys.argv[1],*map(float,sys.argv[2:6]),sys.argv[6]
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ,drop,tr,tx0,ty0=T['occ'].astype(bool),T['drop'].astype(bool),float(T['res']),float(T['x0']),float(T['y0'])
b=open(run+'.jsonl.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
tx,ty,d=[float(v) for v in open(run+'.h2w').read().split(',')]; a=np.radians(d); c,s=np.cos(a),np.sin(a)
S=int(__import__("os").environ.get("S","120"))
W,H=int((x1-x0)*S),int((y1-y0)*S)
py,px=np.mgrid[0:H,0:W]; X=x0+(px+.5)/S; Y=y1-(py+.5)/S
im=np.full((H,W,3),255,np.uint8)
# own grid lookup
MX=c*(X-tx)+s*(Y-ty); MY=-s*(X-tx)+c*(Y-ty)
oi=np.floor((MX-h['x0'])/h['res']).astype(int); oj=np.floor((MY-h['y0'])/h['res']).astype(int)
ins=(oi>=0)&(oj>=0)&(oi<h['w'])&(oj<h['h'])
own=np.full(X.shape,3,np.uint8); own[ins]=g[oj[ins],oi[ins]]
im[own==3]=(235,215,200); im[own==1]=(60,60,230); im[own==2]=(200,0,200)
tj=np.clip(((Y-ty0)/tr).astype(int),0,occ.shape[0]-1); ti=np.clip(((X-tx0)/tr).astype(int),0,occ.shape[1]-1)
to=occ[tj,ti]
im[to&(own!=1)]=(90,90,90); im[to&(own==1)]=(0,0,120)
P=lambda x,y:(int((x-x0)*S),int((y1-y)*S))
R=[json.loads(l) for l in open(run+'.jsonl') if l.startswith('{"d_odom')]
pts=np.array([P(r['truth'][0],r['truth'][1]) for r in R[::3]],np.int32); cv2.polylines(im,[pts],False,(0,0,0),1)
for xx in np.arange(np.ceil(x0),x1,0.5):
  cv2.line(im,P(xx,y0),P(xx,y1),(180,180,180) if xx%1 else (120,120,120),1)
for yy in np.arange(np.ceil(y0),y1,0.5):
  cv2.line(im,P(x0,yy),P(x1,yy),(180,180,180) if yy%1 else (120,120,120),1)
E=[json.loads(l) for l in open(run+'.explore.jsonl')]
Wm=lambda p:(c*p[0]-s*p[1]+tx,s*p[0]+c*p[1]+ty)
glo,ghi=(int(sys.argv[7]),int(sys.argv[8])) if len(sys.argv)>8 else (0,999)
for e in E:
  if 'target' in e and glo<=e['goal']<=ghi:
    for f in e['frontiers']:
      cv2.circle(im,P(*Wm(f['centroid'])),3,(0,170,0),-1)
    q=Wm(e['target']); cv2.circle(im,P(*q),5,(0,140,255),2); cv2.putText(im,str(e['goal']),(P(*q)[0]+5,P(*q)[1]-3),0,0.4,(0,90,200),1)
blk=[x for x in E if 'blocked' in x][-1]['blocked']
for q in blk: cv2.drawMarker(im,P(*Wm(q)),(0,0,255),cv2.MARKER_TILTED_CROSS,12,2)
cv2.putText(im,f"{run} x[{x0},{x1}] y[{y0},{y1}] grid lines 0.5 m",(4,14),0,0.45,(0,0,0),1)
cv2.imwrite(out,im); print(out)

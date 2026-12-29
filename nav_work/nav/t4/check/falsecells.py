import sys,json,math,numpy as np,cv2
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ,tres,tx0,ty0=T['occ'].astype(bool),float(T['res']),float(T['x0']),float(T['y0'])
dist_occ=cv2.distanceTransform((~occ).astype(np.uint8),cv2.DIST_L2,5)*tres
def d_occ(x,y):
    i,j=int((x-tx0)/tres),int((y-ty0)/tres)
    return dist_occ[j,i] if 0<=j<occ.shape[0] and 0<=i<occ.shape[1] else 0.0
for run in sys.argv[1:]:
    b=open(run+'.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
    hx,hy,hd=[float(v) for v in open(run[:-6]+'.h2w').read().split(',')]; ch,sh=math.cos(math.radians(hd)),math.sin(math.radians(hd))
    jj,ii=np.nonzero(g==1); X=h['x0']+(ii+.5)*h['res']; Y=h['y0']+(jj+.5)*h['res']; WX,WY=hx+ch*X-sh*Y,hy+sh*X+ch*Y
    d=np.array([d_occ(x,y) for x,y in zip(WX,WY)])
    # movables
    MV=[json.loads(l) for l in open(run[:-6]+'.mov.jsonl')]
    objs=set()
    pts=[]
    for m in MV[::20]:
        for k,v in (m.get('movables') or {}).items():
            if k.startswith(('obj_','ball_')): pts.append(v)
    pts=np.array(pts)
    mpath=np.array([m['movables']['mover_geom'] for m in MV if m.get('movables') and 'mover_geom' in m['movables']])
    near_obj=np.array([np.min(np.hypot(pts[:,0]-x,pts[:,1]-y))<0.3 for x,y in zip(WX,WY)])
    near_mv=np.array([np.min(np.hypot(mpath[::3,0]-x,mpath[::3,1]-y))<0.25 for x,y in zip(WX,WY)]) if len(mpath) else np.zeros(len(WX),bool)
    f=d>0.10
    c1=f&(d<=0.20)&~near_obj; c2=f&near_obj; c3=f&(d>0.20)&~near_obj
    print('%-10s obstacle cells %d, false(>10cm) %d: within 10-20 cm of truth wall %d, at movable objects(balls/objs) %d, >20 cm & not at objects %d (of these near mover path %d); share of free floor near mover path: n/a'%(run.split('/')[-1][:-6],len(WX),f.sum(),c1.sum(),c2.sum(),c3.sum(),(c3&near_mv).sum()))

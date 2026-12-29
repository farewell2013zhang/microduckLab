import json,sys,math,numpy as np
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ,res,x0,y0=T['occ'].astype(bool),float(T['res']),float(T['x0']),float(T['y0'])
f=sys.argv[1]; ts=[float(x) for x in sys.argv[2:]]
R=[json.loads(l) for l in open(f)]
for t in ts:
    r=min(R,key=lambda r:abs(r['sim_t']-t)); fo=r['follow']; e=fo['est']; od=r['odom']; tr=r['truth']
    dx,dy=e['mode'][0]-od[0],e['mode'][1]-od[1]; c,s=math.cos(od[2]),math.sin(od[2]); bx,by=c*dx+s*dy,-s*dx+c*dy
    C,S=math.cos(tr[2]),math.sin(tr[2]); wx,wy=tr[0]+C*bx-S*by,tr[1]+S*bx+C*by
    # occupied cells within 0.3
    jj,ii=np.nonzero(occ); px=x0+(ii+0.5)*res; py=y0+(jj+0.5)*res
    d=np.hypot(px-wx,py-wy)
    print(t,'spot world (%.2f,%.2f)'%(wx,wy),'robot',[round(v,2) for v in tr],'nearest truth occupied cell %.2f m'%d.min(),'mover',fo['mover_w'])

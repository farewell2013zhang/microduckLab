import json,sys,math,numpy as np
w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
X=[];Y=[];Yc=[]
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow') and r['follow'].get('head')]
    t=np.array([r['sim_t'] for r in R]); yaw=np.unwrap([r['truth'][2] for r in R])
    for k in range(3,len(R)-3):
        fo=R[k]['follow']
        if not(fo['locked'] and fo['in_view'] or (fo['locked'] and fo['obs'])): continue
        if abs(fo['head']['cmd'])>1.3: continue
        yr=(yaw[k+2]-yaw[k-2])/(t[k+2]-t[k-2])
        X.append(yr); Y.append(w(fo['brg_t']-fo['head']['j'])); Yc.append(w(fo['brg_t']-fo['head']['cmd']))
X=np.array(X);Y=np.array(Y);Yc=np.array(Yc)
for lo,hi in [(-2,-0.5),(-0.5,-0.2),(-0.2,0.2),(0.2,0.5),(0.5,2)]:
    m=(X>=lo)&(X<hi)
    print('body yaw rate [%+.1f,%+.1f): n %4d  target brg - head j: mean %+.3f  sd %.3f | brg - cmd mean %+.3f'%(lo,hi,m.sum(),Y[m].mean(),Y[m].std(),Yc[m].mean()))
print('slope (brg-j) vs yaw rate: %.3f s'%np.polyfit(X,Y,1)[0])

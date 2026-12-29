import sys; sys.path.insert(0,'check')
from recon import *
run='gf_s11L3'; R,F=load(run); print(len(R),len(F),F[0][0],F[-1][0],R[0][0],R[-1][0])
acc,walk=counts(R,F,1e9)
a=np.array(list(acc.values())); print('cells',len(a),'with cam',np.sum(a[:,3]>0),'cam>=3',np.sum(a[:,3]>=3),'cam>=3 & no tof',np.sum((a[:,3]>=3)&(a[:,:3].sum(1)==0)))
g,org,co,cc=grid(acc,walk,1.0,3); print('camonly',co.sum(),'camclear',cc.sum(), {k:int(np.sum(g==k)) for k in (0,1,2,3,5)})
g0,_,_,_=grid(acc,walk,0,0); print('nocam', {k:int(np.sum(g0==k)) for k in (0,1,2,3,5)})
# real final grid in world box
b=open(run+'.jsonl.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); G=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
tx,ty,d=[float(v) for v in open(run+'.h2w').read().split(',')]; an=np.radians(d); c,s=np.cos(an),np.sin(an)
jj,ii=np.mgrid[0:h['h'],0:h['w']]; mx=h['x0']+(ii+.5)*h['res']; my=h['y0']+(jj+.5)*h['res']
X=c*mx-s*my+tx; Y=s*mx+c*my+ty
box=(X>=0.9)&(X<=4.0)&(Y>=-1)&(Y<=0.9)
print('real final grid box', {k:int(np.sum(G[box]==k)) for k in (0,1,2,3)})
x0,y0=org; i0=int((0.9-x0)/SRES); i1=int((4.0-x0)/SRES); j0=int((-1-y0)/SRES); j1=int((0.9-y0)/SRES)
print('recon final box cam', {k:int(np.sum(g[j0:j1,i0:i1]==k)) for k in (0,1,2,3,5)}, 'camonly',co[j0:j1,i0:i1].sum())
print('recon final box nocam', {k:int(np.sum(g0[j0:j1,i0:i1]==k)) for k in (0,1,2,3,5)})

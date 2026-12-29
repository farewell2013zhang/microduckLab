import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t61b')
import common61b as C, numpy as np, corr61b as CB
st,tag,fr,oi=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); lags=[int(x) for x in sys.argv[5].split(',')]
clip=C.clip_of(st,tag); src,tr=C.extra_objects(st,tag,fr)[oi]; f0=min(tr); m=tr[f0]; ys,xs=np.nonzero(m); xs=xs.astype(np.float32); ys=ys.astype(np.float32)
for L in lags:
  R_,t_=clip.rel(f0,f0+L); Rt=C.np.load(f'{C.M.N}/diag45/out/{tag}.pose45.npz')
  out=[]
  for J in (2,4,6,9,12,16):
    a,f,u,i=CB.corr_off(clip,f0,f0+L,xs,ys,(0.,0.),J); out.append((J,round(a.mean(),2),round(u.mean(),2)))
  print(L,out)
# true vs estimated pose error at blob for lags
Z=np.load(f'{C.M.N}/diag45/out/{tag}.pose45.npz'); Re,Rt=Z['Re'],Z['Rt']
for L in lags:
  k=f0+L; E=(Re[k].T@Re[f0])@(Rt[k].T@Rt[f0]).T; print('rot err px',L,round(np.arccos(np.clip((np.trace(E)-1)/2,-1,1))*C.M.KH[0,0],2), 'trans err cm', np.round(((Z['Ce'][f0]-Z['Ce'][k])-(Z['Ct'][f0]-Z['Ct'][k]))*100,2))

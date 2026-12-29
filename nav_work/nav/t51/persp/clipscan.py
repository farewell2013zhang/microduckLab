"""t51/persp/clipscan.py: frames where the near plane (0.142 m) cuts a VISIBLE part of the mover box: box surface sampled, a point counts
if 0 < depth < 0.142 and its projection lies inside the 360x640 image (i.e. it would be visible but is clipped away)."""
import sys, json, numpy as np
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0,f'{N}/seg44'); sys.path.insert(0,f'{N}/t51'); import render44 as R4, clip51 as CL
g=np.linspace(0,1,12)
for s in sys.argv[1:]:
    tag='t42v_l_'+s
    Z=np.load(f'{N}/diag45/out/{tag}.pose45.npz'); T=Z['sim_t']; Rt=Z['Rt']; Ct=Z['Ct']
    mv=json.load(open(f'{N}/t34/mover_l_{s}.json')); mt,mx,my,myaw=R4.mover_track(tag)
    bad=[]
    for f in range(len(T)):
        x,y,yw=[np.interp(T[f],mt,a) for a in (mx,my,myaw)]
        P=R4.corners(x,y,yw,mv['size']); dc=(P-Ct[f])@Rt[f]
        if dc[:,2].min()>=0.142: continue
        lo=dc.min(0); hi=dc.max(0)
        # dense sample of the box hull via corner convex combos on a grid (box = affine image of a cube)
        o=P[0]; ax=[P[i]-o for i in (1,3,4)] if True else None
        Q=[]
        for a in g:
            for b in g:
                for c in (0,1):
                    for perm in ((a,b,c),(a,c,b),(c,a,b)):
                        Q.append(perm)
        Q=np.array(Q)
        # use bounding parametrisation from corners: find the 3 edge vectors from corner 0
        V=P[1:]-P[0]; E=None
        import itertools
        for i,j,k in itertools.combinations(range(7),3):
            a,b,c=V[i],V[j],V[k]
            if abs(a@b)<1e-6 and abs(a@c)<1e-6 and abs(b@c)<1e-6: E=np.stack([a,b,c]); break
        W=P[0]+Q@E; dw=(W-Ct[f])@Rt[f]
        z=dw[:,2]; m=(z>0)&(z<0.142)
        if not m.any(): continue
        u=dw[m,0]/z[m]*434.56+179.5; v=dw[m,1]/z[m]*434.56+319.5
        if ((u>=0)&(u<360)&(v>=0)&(v<640)).any(): bad.append(f)
    ev=[]
    for f in bad:
        if ev and f-ev[-1][1]<=1: ev[-1][1]=f
        else: ev.append([f,f])
    print(s,len(bad),'frames',len(ev),'events',[tuple(e) for e in ev]); print('   old',CL.EV[tag], sum(b-a+1 for a,b in CL.EV[tag]),'frames')

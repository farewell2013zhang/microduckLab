import json,sys,math,numpy as np
# per group: in-view seconds in follow goals, loss onsets, loss rate per in-view minute, mean in-view episode, share of episodes > 3 s
for grp in sys.argv[1:]:
    fs=grp.split(',')
    ivs=0; eps=[]; nl=0; ret={1:[0,0],3:[0,0]}; brate=[]
    for f in fs:
        R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
        t=np.array([r['sim_t'] for r in R]); iv=np.array([r['follow']['in_view'] for r in R]); fol=np.array([r['follow'].get('kind')=='follow' for r in R])
        spd=np.array([r['follow']['spd_t'] for r in R])
        dt=np.diff(t,append=t[-1]); ivs+=(dt*iv*fol).sum()
        k=0
        while k<len(R):
            if iv[k] and fol[k] and (k==0 or not iv[k-1]):
                j=k
                while j<len(R) and iv[j]: j+=1
                eps.append(t[min(j,len(R)-1)]-t[k]); k=j
            else: k+=1
        # retention: frames in view & moving (>0.2), in view at t+h?
        for h in (1,3):
            idx=np.searchsorted(t,t+h)
            ok=(idx<len(t))&iv&fol&(spd>0.2)
            ret[h][0]+=ok.sum(); ret[h][1]+=iv[idx[ok]].sum()
    eps=np.array(eps)
    print('%-40s inview %5.0f s, episodes %3d, median %.1f s, mean %.1f, >3s %.0f%%, P(iv at +1s | iv & moving) %.2f, +3s %.2f'%(fs[0].split('/')[-1][:4]+' x%d'%len(fs),ivs,len(eps),np.median(eps),eps.mean(),100*np.mean(eps>3),ret[1][1]/ret[1][0],ret[3][1]/ret[3][0]))

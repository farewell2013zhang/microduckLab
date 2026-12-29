"""t13a/holdan13.py SUF: hold frames (tr has 'hold') and mem relocks (path mem@) on / wrong / visible, by the lock's start speed."""
import sys, json, numpy as np
O='/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'; R9='/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS=[f'{a}_l_s{s}' for a in ('t9b','t9f1','t9f2','t9f12') for s in (37,39,42)]
suf=sys.argv[1]; H=dict(n=0,on=0,vw=0,vis=0,tmov=0,tmov_on=0); M=dict(n=0,on=0,vw=0,frames=0); C=dict(n=0,on=0,vw=0,frames=0)
for t in TAGS:
    Z=np.load(f'{O}/frames_{t}_rp_{suf}_v.npz'); trk,vis,on=Z['trk'],Z['vis'],Z['on']; n=len(trk)
    K=[json.loads(l) for l in open(f'{O}/out/{t}.trk_rp_{suf}.jsonl')][:n]; sp=np.load(f'{R9}/{t}.truth.npz')['speed'][:n]
    for i,k in enumerate(K):
        tr=k.get('tr') or []
        if 'hold' in tr:
            H['n']+=1; H['on']+=int(on[i]); H['vis']+=int(vis[i]); H['vw']+=int(vis[i] and not on[i])
            if sp[i]>=0.05: H['tmov']+=1; H['tmov_on']+=int(on[i])
        if k['st']=='track' and k['path'].startswith('mem@') and (i==0 or K[i-1]['path']!=k['path']):
            kind = tr[-1] if tr and isinstance(tr[-1],str) else '?'
            D = M if kind=='mem' else C
            j=i
            while j<n and K[j]['path']==k['path'] and K[j]['st']=='track': j+=1
            D['n']+=1; D['on']+=int(on[i:j].sum()); D['vw']+=int((vis&~on)[i:j].sum()); D['frames']+=j-i
print(suf,'hold frames',H,'\n  mem relocks',M,'\n  other forced (chain)',C)

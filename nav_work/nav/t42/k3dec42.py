"""t42/k3dec42.py (main session 2026-12-18): kept3 decomposition on valid k3 frames (huge truth boxes excluded), t34s vs t42f 24 pairs."""
import numpy as np, json, glob, sys
sys.path.insert(0,'t36'); import fair36 as F
from collections import Counter
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'
SEEDS=[214,216,217,218,219,220,222,224,226,227,228,229,230,232,233,234,236,237,238,239,240,241,242,246]
for arm in ('t34s','t42f'):
    C=Counter()
    for s in SEEDS:
        tag=f'{arm}_l_s{s}'
        try: Q=np.load(f'{N}/t34/truth/frames_{tag}_live_v19.npz'); Z=np.load(f'{N}/t34/truth/{tag}.truth19.npz')
        except Exception as e: continue
        n=len(Q['vis']); vis,on,trk=Q['vis'][:n].astype(bool),Q['on'][:n].astype(bool),Q['trk'][:n].astype(bool)
        sp=Z['speed'][:n]; k3,fk,_,mov=F.masks(vis,sp)
        huge=((Z['x1']-Z['x0'])[:n]>360)|((Z['y1']-Z['y0'])[:n]>640)
        # seen moving: visible & moving frames in the 3 s before the current stop (or now moving)
        seenm=np.zeros(n,bool); last=-1e9
        for i in range(n):
            if vis[i] and sp[i]>0.1: last=i
            seenm[i]= sp[i]>0.1 or (i-last)<=int(6*15)   # visible-moving within 3 s before stop + up to 3 s stop
        rows=[json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows=[r for r in rows if r.get('sim_t') is not None]
        rt=np.array([r['sim_t'] for r in rows]); st=[r['st'] for r in rows]
        k=np.clip(np.searchsorted(rt,Z['sim_t'][:n]),0,len(rt)-1)
        for i in np.flatnonzero(k3):
            if huge[i]: C['k3 huge-box']+=1; continue
            if not seenm[i]: C['k3 never seen moving']+=1; continue
            C['k3 valid']+=1
            if on[i]: C['on']+=1
            elif trk[i]: C['lock wrong']+=1
            else: C['no lock: '+('fixate (hidden candidate)' if st[k[i]]=='fixate' else st[k[i]])]+=1
    v=C['k3 valid']; tot=v+C['k3 huge-box']+C['k3 never seen moving']
    print(arm,'k3 frames',tot,'huge',round(100*C['k3 huge-box']/tot,1),'% never-seen-moving',round(100*C['k3 never seen moving']/tot,1),'%')
    for kk,x in sorted(C.items(),key=lambda a:-a[1]):
        if kk.startswith('k3'): continue
        print(f'   {kk:32s} {100*x/v:5.1f} % of valid k3')
print('--- detail t42f / t34s')
for arm in ('t34s','t42f'):
    C=Counter(); H=Counter()
    for s in SEEDS:
        tag=f'{arm}_l_s{s}'
        Q=np.load(f'{N}/t34/truth/frames_{tag}_live_v19.npz'); Z=np.load(f'{N}/t34/truth/{tag}.truth19.npz')
        n=len(Q['vis']); vis,on,trk=Q['vis'][:n].astype(bool),Q['on'][:n].astype(bool),Q['trk'][:n].astype(bool)
        sp=Z['speed'][:n]; k3,fk,_,mov=F.masks(vis,sp)
        huge=((Z['x1']-Z['x0'])[:n]>360)|((Z['y1']-Z['y0'])[:n]>640)
        for i in np.flatnonzero(k3&huge): H['on' if on[i] else ('wrong' if trk[i] else 'none')]+=1
        rows=[json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows=[r for r in rows if r.get('sim_t') is not None]
        rt=np.array([r['sim_t'] for r in rows]); k=np.clip(np.searchsorted(rt,Z['sim_t'][:n]),0,len(rt)-1)
        fxt=[rows[k[i]]['sim_t'] for i in range(n)]
        # last fixation-related event time
        evt=np.array([r['sim_t'] for r in rows if r['st'] in ('fixate','fxrej')])
        for i in np.flatnonzero(k3&~huge):
            r=rows[k[i]]
            if r['st']=='fixate':
                ok = r.get('u') is not None and Z['x0'][i]-15<=r['u']<=Z['x1'][i]+15 and Z['y0'][i]-15<=r['v']<=Z['y1'][i]+15
                C['fixate, candidate ON target' if ok else 'fixate, candidate elsewhere']+=1
            elif not trk[i] and arm=='t42f':
                dt=Z['sim_t'][i]-evt[evt<=Z['sim_t'][i]].max() if (evt<=Z['sim_t'][i]).any() else 99
                C['no lock, <3 s after a fixation' if dt<3 else 'no lock, other']+=1
            elif not trk[i]: C['no lock']+=1
        C['valid']+=int((k3&~huge).sum())
    v=C.pop('valid'); print(arm, {kk:f'{100*x/v:.1f}%' for kk,x in C.items()}, '| huge-box k3 frames:', {kk:f'{100*x/sum(H.values()):.0f}%' for kk,x in H.items()})

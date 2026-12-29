import json,sys,numpy as np
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    k0=next((i for i,r in enumerate(R) if r['follow'].get('on')),None)
    if k0 is None: print(f,'none'); continue
    W=R[k0:]
    t=np.array([r['sim_t'] for r in W]); dt=np.diff(t,append=t[-1])
    fol=np.array([r['follow'].get('kind')=='follow' for r in W]); iv=np.array([r['follow']['in_view'] for r in W])
    lk=np.array([r['follow']['locked'] for r in W])
    mvd=[r['follow'].get('mover_w') for r in W]
    # mover path length in window, mover speed share
    sp=np.array([r['follow']['spd_t'] for r in W])
    print('%-12s t_fol %4.0f s  in_view_fol %5.1f%%  locked_fol %5.1f%%  mover moving(>0.1) %4.1f%%  t_acq %4.0f'%(f.split('/')[-1][:-6],(dt*fol).sum(),100*(dt*fol*iv).sum()/(dt*fol).sum(),100*(dt*fol*lk).sum()/(dt*fol).sum(),100*(dt*fol*(sp>0.1)).sum()/(dt*fol).sum(),W[0]['sim_t']))

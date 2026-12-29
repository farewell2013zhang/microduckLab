import sys; sys.path.insert(0,'.')
import track_sim as T
grid=[dict(tolerance_px=a,diff_threshold=b,min_area=c) for a in (1,2) for b in (18,24) for c in (15,30)]
for g in grid:
    bad=sum(T.run(n,15,s,False,T.build_model(T.RED),**g)['lock_starts'] for n in ('static','static_scan') for s in (0,1,2))
    o=[T.run(n,15,s,False,T.build_model(T.RED),**g) for n in ('circle','fast','approach') for s in (0,1)]
    print(g,'false locks',bad,'acq',[x['acquired_s'] for x in o],'lock',[x['locked_pct'] for x in o],flush=True)

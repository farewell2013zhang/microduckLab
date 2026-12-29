import sys,json; sys.path.insert(0,'.')
import track_sim as T
for n,s in (('circle',0),('circle',2),('fast',2),('approach',1),('crossing',0),('rolling',0),('static_scan',0)):
    x=T.run(n,15,s,False,T.build_model(T.RED))
    print(n,s,{k:x[k] for k in('locked_pct','lock_starts','wrong_lock_starts','wrong_frames','tracked_frames','acquired_s','drops_to_acquire','drops')},flush=True)

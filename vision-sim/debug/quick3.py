import sys,json; sys.path.insert(0,'.')
import track_sim as T
for n,s in (('circle',0),('fast',2),('crossing',2),('rolling',2),('two_objects',1),('static_scan',0)):
    x=T.run(n,15,s,False,T.build_model(T.RED),v2=True)
    print(n,s,{k:x[k] for k in('locked_pct','lock_starts','wrong_lock_starts','wrong_frames','tracked_frames','acquired_s')},flush=True)

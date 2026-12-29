import sys; sys.path.insert(0,'.')
import track_sim as T
for n,s in (('approach',1),('approach',2)):
    x=T.run(n,15,s,False,T.build_model(T.RED),v2=True,)
    print(n,s,{k:x[k] for k in('locked_pct','locked_visible_pct','acquired_s','lock_starts','wrong_lock_starts','wrong_frames','tracked_frames','drops')},flush=True)

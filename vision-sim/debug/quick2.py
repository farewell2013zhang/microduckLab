import sys,json; sys.path.insert(0,'.')
import track_sim as T
for v2 in (False,True):
  for n,s in (('approach',0),('approach',1),('circle',2),('fast',2),('crossing',0)):
    x=T.run(n,15,s,False,T.build_model(T.RED),v2=v2)
    print('v2' if v2 else 'v1',n,s,{k:x[k] for k in('locked_pct','lock_starts','wrong_lock_starts','wrong_frames','tracked_frames','acquired_s','tracker_ms_median','drops')},flush=True)

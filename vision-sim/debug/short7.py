import sys; sys.path.insert(0,'.')
import heldout as H, track_sim as T
from pathlib import Path
T.OUT=Path('/private/tmp/audit_smoke'); T.OUT.mkdir(exist_ok=True)
for w,s in (('static',0),('static_scan',1),('tile_fast',300),('walker_on_wood',300),('wood_circle',300),('carpet_rolling',300),('stop_and_go',300)):
    if w.startswith('static'): r=T.run(w,15,s,False,T.build_model(T.RED),v2=True,scene=True,stem='st'); r['world']=w
    else: r=H.run_world(w,s,False,True)
    print({k:r[k] for k in('world','locked_pct','well_outlined_pct','lock_starts','wrong_frames','tracker_ms_median','drops')},flush=True)

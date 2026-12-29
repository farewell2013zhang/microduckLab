import sys,json; sys.path.insert(0,'.')
from pathlib import Path
import heldout as H, track_sim as T
old={(r['world'],r['seed']):r for r in json.load(open('runs_heldout/summary.json'))}
picks={'good':[('carpet_rolling',300),('pulsing_light_circle',300),('stop_and_go',300),('wood_fast',300)],'partial':[('wood_circle',300),('tile_approach',301)],'bad':[('walker_on_wood',300),('plain_crossing',300),('tile_fast',301),('pulsing_light_wood',300)]}
for g,items in picks.items():
    T.OUT=Path('samples')/g; T.OUT.mkdir(parents=True,exist_ok=True)
    for w,s in items:
        r=H.run_world(w,s,True); o=old[(w,s)]
        print(g,w,s,'lock',r['locked_pct'],'outlined',r['well_outlined_pct'],'same as eval',r['locked_pct']==o['locked_pct'],flush=True)

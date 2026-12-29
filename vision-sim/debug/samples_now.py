"""Re-run the ten good / partial / bad sample runs with the CURRENT main tracker and sort the videos
by this run's own scores (not the old labels). Cut lines are only for sorting what to look at:
well outlined >= 80 % of frames -> good, < 50 % -> bad, otherwise partial. Picked runs, not an
evaluation.  python debug/samples_now.py"""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, '.')
import heldout as H, track_sim as T

RUNS = [('carpet_rolling', 300), ('pulsing_light_circle', 300), ('stop_and_go', 300), ('wood_fast', 300),
        ('wood_circle', 300), ('tile_approach', 301),
        ('walker_on_wood', 300), ('plain_crossing', 300), ('tile_fast', 301), ('pulsing_light_wood', 300)]
out = Path('samples/main_tracker')
work = out / '_run'
work.mkdir(parents=True, exist_ok=True)
T.OUT = work
rows = []
for w, s in RUNS:
    r = H.run_world(w, s, True)
    group = 'good' if r['well_outlined_pct'] >= 80 else 'bad' if r['well_outlined_pct'] < 50 else 'partial'
    (out / group).mkdir(exist_ok=True)
    for f in work.glob(f'{w}_s{s}*'):
        shutil.move(str(f), str(out / group / f.name))
    rows.append(dict(world=w, seed=s, group=group, locked_pct=r['locked_pct'], well_outlined_pct=r['well_outlined_pct'],
                     not_object_frames=r.get('not_object_frames'), tracker_ms_median=r.get('tracker_ms_median')))
    print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(out / 'summary.json', 'w'), indent=1)
shutil.rmtree(work, ignore_errors=True)
print('done')

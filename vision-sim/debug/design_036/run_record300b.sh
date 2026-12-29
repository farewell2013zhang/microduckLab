#!/bin/zsh
# 036 step 3c: re-record the 10 tuning worlds with the upright-trained SurfaceNet; recordings first (lock rates), then caches.
P=~/MicroduckLab/.venvs/vision-sim/bin/python
export CLAUDE_JOB_DIR=/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad
cd ~/MicroduckLab/vision-sim
W=(wood_fast:300 carpet_rolling:300 pulsing_light_circle:300 stop_and_go:300 wood_circle:300 tile_approach:301 walker_on_wood:300 plain_crossing:300 tile_fast:301 pulsing_light_wood:300)
for ws in $W; do
  w=${ws%%:*}; s=${ws##*:}
  [[ -f data/seq029/${w}_s${s}.npz ]] || { echo "== $w record"; $P debug/design_029/record_runs.py $ws 2>&1 | grep -v Warn | tail -1; }
done
echo RECORDS_DONE; exit 0
for ws in $W; do
  w=${ws%%:*}
  [[ -f data/seq029/cam_${w}.npz ]]  || { echo "== $w camera"; $P debug/design_029/cache_camera.py $w 2>&1 | grep -v Warn | tail -1; }
  [[ -f data/seq029/raft_${w}.npz ]] || { echo "== $w raft";   $P debug/design_029/cache_raft.py $w 2>&1 | grep -v Warn | tail -1; }
  [[ -f data/seq029/depth_${w}.npy ]] || { echo "== $w depth"; $P debug/design_032/cache_depth.py $w 2>&1 | grep -v Warn | tail -1; }
done
echo RECORD300B_DONE

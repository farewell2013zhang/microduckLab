#!/bin/zsh
# 036g: record the six held-out worlds (seed 303) with the current code, then compare camera estimates.
P=~/MicroduckLab/.venvs/vision-sim/bin/python
cd ~/MicroduckLab/vision-sim
export REC_OUT=data/heldout303
W=(rival_on_wood:303 camo_wood:303 capsule_carpet:303 cylinder_tile_pulsing:303 walker_on_tile:303 stop_and_go_wood:303)
for ws in $W; do w=${ws%%:*}; [[ -f data/heldout303/${w}_s303.npz ]] || $P debug/design_029/record_runs.py $ws 2>&1 | grep -v Warn | grep "{\|Error\|Trace"; done
echo RECORDS_DONE
$P /private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/cmp_heldout.py rival_on_wood camo_wood capsule_carpet cylinder_tile_pulsing walker_on_tile stop_and_go_wood 2>&1 | grep -v Warn
echo CMP_DONE

#!/bin/zsh
# waits for the seed-302 baseline validation to finish (one heavy process at a time), then:
# frame-only judge with per-pixel evidence (seed 300) -> transition calibration -> two-sided smoothing + scoring
P=~/MicroduckLab/.venvs/vision-sim/bin/python
export CLAUDE_JOB_DIR=/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad
cd ~/MicroduckLab/vision-sim
until grep -q ALL_DONE ~/MicroduckLab/vision-sim-val/validation3_log.txt 2>/dev/null && ! pgrep -f run_validation3.sh >/dev/null; do sleep 60; done
echo "== frame-only judge"
$P -u debug/design_033/complete_v3.py pulsing_light_wood walker_on_wood wood_fast carpet_rolling pulsing_light_circle stop_and_go wood_circle tile_approach plain_crossing tile_fast --no-temporal --save-lc 2>&1 | grep -v Warn | grep -v "^   " > debug/design_034/frame_only.txt
cat debug/design_034/frame_only.txt
echo "== calibrate"
$P -u debug/design_034/smooth.py --calib 2>&1 | grep -v Warn | tee debug/design_034/smooth_calib.txt
echo "== smooth"
$P -u debug/design_034/smooth.py 2>&1 | grep -v Warn | tee debug/design_034/smooth_seed300.txt
echo CHAIN_DONE

#!/bin/zsh
# full run of the 10 seed-300 runs; stops at the first wrong frame (user rule). $1 = output file, rest = flags
P=~/MicroduckLab/.venvs/vision-sim/bin/python
export CLAUDE_JOB_DIR=/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad
cd ~/MicroduckLab/vision-sim
out=$1; shift
$P -u debug/design_033/complete_v3.py pulsing_light_wood walker_on_wood wood_fast carpet_rolling pulsing_light_circle stop_and_go wood_circle tile_approach plain_crossing tile_fast "$@" 2>&1 | grep --line-buffered -v Warn > $out &
while sleep 5; do
  if grep -q "drawn:" $out; then sleep 3; pkill -f "design_033/complete_v3.py"; echo STOPPED_AT_FIRST_ERROR; break; fi
  if ! pgrep -f "design_033/complete_v3.py" >/dev/null; then echo FINISHED; break; fi
done
grep -v "^CAL" $out | cut -c1-900

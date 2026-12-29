#!/bin/zsh
# bias_sweep.sh SEEDS...: SLAM replay on mc_s*_L* logs for 4 settings; one line per run
N=/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav
P=~/MicroduckLab/.venvs/vision-sim/bin/python
mkdir -p $N/sr/b
for L in 1 2 3; do for s in "$@"; do for cfg in ${=CFGS:-base}; do
  c=$cfg; [[ $cfg == base ]] && c=""
  o=$N/sr/b/s${s}_L${L}_${cfg//[=,]/_}.jsonl
  r=$(SLAMP=$c ~/MicroduckLab/vision-rs/target/release/slam_replay $N/mc_s${s}_L$L.jsonl $o)
  e=$($P ~/MicroduckLab/vision-sim/debug/design_054/eval_slam.py $o $o.png 2>&1)
  b=$(echo $r | grep -o 'bias [-0-9.]*' | cut -d' ' -f2)
  fin=$(echo $e | grep '^  final' | sed 's/.*mean *\([0-9.]*\) cm  max *\([0-9.]*\) cm.*heading mean *\([0-9.]*\) max *\([0-9.]*\).*/\1 \2 \3 \4/')
  loc=$(echo $e | grep 'local.*final' | sed 's/.*relative error mean *\([0-9.]*\) cm.*heading mean *\([0-9.]*\).*/\1 \2/')
  kept=$(echo $e | grep 'loop edges kept' | sed 's/.*graph: \([0-9]*\), of them wrong: \([0-9]*\)/\1 \2/')
  mp=$(echo $e | grep 'map obstacle' | sed 's/.*within 5 cm of a true obstacle \([0-9]*\)%.*median \([0-9.]*\) cm/\1 \2/')
  echo "s$s L$L $cfg | final $fin | local $loc | kept/wrong $kept | map5cm% med $mp | bias ${b:--}"
done; done; done

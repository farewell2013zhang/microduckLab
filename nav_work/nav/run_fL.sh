#!/bin/zsh
# run_fL.sh MAP K (2026-11-29, design 054 17.32): run_f.sh at error level 3 (spin and nav runs), map gx4_sMAPL3, tags sMAPkKL3, reloc with the 17.31 free-space check.
# run_f.sh MAP K (step F live trial, design 054 17.27, 2026-11-28): kidnap = the twin restarted at a random pose
# (e/start.py seed 1000*MAP+K; odometry starts afresh, the robot does not know where it is), map = the GV4 explore run
# of seed MAP (g/gx4_sMAP.*). 1) one spin in place (EXPLORE=1 EXPLORE_S=1: the first spin, then "home" = where it
# started), head camera recorded (render-time stamps); 2) g4/reloc.py -> map pose or unknown; 3) if known: NAV=1 on
# the MAP run's own map from MCL_INIT = that pose, to 3 random goals (start.py seeds 100000*MAP+10K+i), eval_nav.py.
# Uses nav_work/target_f (vision-rs nav-door-try + MCL_INIT).
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
D=$HOME/MicroduckLab/vision-sim/debug/design_054
BIN=$HOME/MicroduckLab/nav_work/target_f/release/vnav-twin
m=$1; k=$2; q=${m}k$k; out=$HOME/MicroduckLab/vision-sim/data/stepG_cam4/s${q}L3
[ -d $out ] && { echo "$out exists, not overwriting"; exit 1; }
export DUCK_SIM_START=$($PY $N/e/start.py $((1000*m+k)))
echo "trial $q start $DUCK_SIM_START"; df -h / | tail -1
export CAM_STAMP_LOG=$N/g/stamps_gx4_s${q}L3.txt; rm -f $CAM_STAMP_LOG
$N/restart_cam.sh 2>&1 | tail -1
$PY $D/log_cam2.py $out 0.12 &
cpid=$!
echo '{"explore": true}' > $N/f/g_explore.json
env ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03 SLAM_MH=1 SLAM_SCALE=1 LOG_TOF=1 EXPLORE=1 EXPLORE_S=1 $BIN $N/f/g_explore.json $N/g/gx4_s${q}L3.jsonl | grep -v "^goal" | tail -1
kill $cpid 2>/dev/null; sleep 1
echo "frames $(wc -l < $out/index.txt)"
R=$(SEEDSUF=L3 ODOKEY=d_odom $PY $N/g4/reloc.py $m $q 2>/dev/null | tail -1); echo "$R"
init=$(echo "$R" | $PY -c "import json,sys; d=json.loads(sys.stdin.read()); print(d.get('mcl_init',''))")
if [ -n "$init" ]; then
  G=$N/f/goals_${q}L3.json
  echo "{\"goals\": [$(for i in 0 1 2; do $PY $N/e/start.py $((100000*m+10*k+i)) | cut -d, -f1,2 | sed 's/^/[/;s/$/]/'; done | paste -sd, -)]}" > $G
  M=$N/g/gx4_s${m}L3.jsonl.slam.grid
  env ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03 NAV=1 MCL=$M MCL_H2W=$(cat $N/g/gx4_s${m}L3.h2w) ROUTE=$M MCL_INIT=$init $BIN $G $N/f/nav_${q}L3.jsonl | grep -c reached | sed 's/^/robot said reached: /'
  $PY $D/eval_nav.py $N/f/nav_${q}L3.jsonl $M $N/g/gx4_s${m}L3.h2w $HOME/MicroduckLab/vision-sim/samples/design_054/f_${q}L3 2>&1 | tail -12
fi
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
echo "== step F L3 trial ${q}L3 done"

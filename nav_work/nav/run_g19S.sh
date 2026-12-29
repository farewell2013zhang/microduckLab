#!/bin/zsh
# run_g19S.sh SEED: robust yaw estimate (anchors 150-360 deg, rate match, median of >=3 anchors, last 150 rows; check 17) + YAW_EST_RETRO (YR, default 1: one-time heading fix when k is first set) (target_gc18). Was: run_g18S.sh SEED: run_g17S.sh with yaw estimate started by one pair >= 300 deg, rows not cleared (target_gc17). Was: run_g17S.sh SEED: run_g16S.sh with yaw estimator fix (pairs >= 150 deg, turn^2 weights, 4 turns + 6 pairs, |k| < 0.015 = 0; target_gc16) and MAP_HIT_EVID default 0 (check 15: removed a true nightstand corner, no chatter gain). Was: run_g16S.sh SEED: run_g15S.sh after review (TILT_EST 0.02 gated) + EXPLORE_TRY_TURN (TTN, default 1) + MAP_HIT_EVID (HE, default 2) (17.47, target_gc15). Was: run_g15S.sh SEED: run_g14S.sh + YAW_SCALE_EST (YE, default 1) + TILT_EST (TIE, default 0.05) (17.47, target_gc15). Was: run_g14S.sh SEED: run_g13S.sh + EXPLORE_TRY_EXIT (TE, default 1; 17.47, target_gc14). Was: run_g13S.sh SEED: run_g12S.sh with drop confirmation by NoFloor count (17.47, target_gc13). Was: run_g12S.sh SEED: run_g11S.sh + MAP_HIT_CONFIRM (HC, default 0.5; 17.47, target_gc12). Was: run_g11S.sh SEED: run_g10L.sh + real-robot stress (17.47, target_gc11; STL/SG/SLAG/STI env override). Was: run_g10L.sh SEED: run_g9L.sh + TURN_FREE (17.46l, target_gc10). Was: run_g9L.sh SEED: run_g8L.sh + EXPLORE_LOOK_OK + EXPLORE_TRY_SIDE (17.46j, target_gc7). Was: run_g7L.sh + ESCAPE_SWEEP + EXPLORE_TRY_MOVE (17.46h, binary target_gc7). Was: run_g6L.sh + MAP_HIT_KEEP (17.46d, binary target_gc6). Was: run_g6L.sh SEED (2026-11-30, design 054 17.45): run_gfL.sh + camera thing points (FLOOR_THING, CAM_THING_KEEP 2),
# EXPLORE_SMALL_UNREACH 0.1, EXPLORE_LOOK_LAST, EXPLORE_TIGHT_PREFER, EXPLORE_TRY_CENTRE 2; binary target_gc5
# FLOOR_OUT -> g/TAG.floor.txt, twin target_gc5 CAM_FLOOR_LIVE + SLAM_CAM_FLOOR (CAMF, default 1,3). Also writes .slam.walk.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
s=$1; tag=${TAG:-s9}_s${s}L3
mkdir -p $N/g
export DUCK_SIM_START=$($PY $N/e/start.py $s)
echo "start $DUCK_SIM_START"; df -h / | tail -1
[ -f $N/g/$tag.jsonl ] && { echo "$tag exists, not overwriting"; exit 1; }
export CAM_STAMP_LOG=$N/g/stamps_${tag}.txt; rm -f $CAM_STAMP_LOG $N/g/$tag.cam.txt $N/g/$tag.floor.txt
$N/restart_cam.sh 2>&1 | tail -1
FLOOR_THING=1 FLOOR_OUT=$N/g/$tag.floor.txt $PY $N/g11/vmh_live.py $N/g/$tag.jsonl $CAM_STAMP_LOG $N/g/$tag.cam.txt 0.72 > $N/g/$tag.vmh.log 2>&1 &
echo '{"explore": true}' > $N/g/g_explore.json
env ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03 SLAM_MH=1 SLAM_SCALE=1 SLAM_MH_CAM=1 CAM_MH_LIVE=$N/g/$tag.cam.txt EXPLORE_LOOK=1 EXPLORE_TRY=1 EXPLORE_TRY_GAP=${TRY_GAP:-0} SLAM_CAM_FLOOR=${CAMF:-1,3} CAM_FLOOR_LIVE=$N/g/$tag.floor.txt CAM_THING_KEEP=${KEEP:-2} EXPLORE_SMALL_UNREACH=${SU:-0} EXPLORE_LOOK_LAST=${LL:-1} EXPLORE_TIGHT_PREFER=${TP:-1} EXPLORE_TRY_CENTRE=${TC:-2} CAM_THING_RATIO=${CR:-0} EXPLORE_TRY_THING=${TT:-2} EXPLORE_TRY_CENTRE_FIX=${CF:-1} EXPLORE_REACH_FAR=${RF:-0.4} NAV_THING_LOCAL=${TL:-1} MAP_HIT_KEEP=${HK:-1} ESCAPE_SWEEP=${ES:-1} EXPLORE_TRY_MOVE=${TM:-0.3} EXPLORE_LOOK_OK=${LO:-1} EXPLORE_TRY_SIDE=${TS:-1} TURN_FREE=${TF:-1} STRESS_TOF_LOCAL=${STL:-1} MAP_HIT_CONFIRM=${HC:-0.5} EXPLORE_TRY_EXIT=${TE:-1} YAW_SCALE_EST=${YE:-1} YAW_EST_RETRO=${YR:-1} TILT_EST=${TIE:-0.02} EXPLORE_TRY_TURN=${TTN:-1} MAP_HIT_EVID=${HE:-0} STRESS_GYRO=${SG:-1,0.03} STRESS_LAG_MS=${SLAG:-30} STRESS_TILT=${STI:-1,0.5} LOG_TOF=1 EXPLORE=1 $HOME/MicroduckLab/nav_work/target_gc18/release/vnav-twin $N/g/g_explore.json $N/g/$tag.jsonl | grep -v "^goal" | tail -4
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
wait
cat $N/g/$tag.vmh.log; echo "== $tag: $(wc -l < $N/g/$tag.cam.txt) camera rows"
$PY /Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py $N/g/$tag.jsonl $N/g/${tag}_cov.png 2>&1 | tail -15

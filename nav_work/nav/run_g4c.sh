#!/bin/zsh
# run_g4c.sh SEED [L3] (2026-11-29, design 054 17.36): GV4 step G data explore run (as run_g4.sh / run_g4L.sh: frames saved to
# stepG_cam4/sSEED[L3], tag gx4_sSEED[L3], so reloc.py / run_f*.sh work unchanged) WITH the live camera Manhattan
# heading of 17.35 (g11/vmh_live.py as a second camera reader -> g/TAG.cam.txt; nav_work/target_gc SLAM_MH_CAM=1).
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
D=$HOME/MicroduckLab/vision-sim/debug/design_054
s=$1; lv=$2; tag=gx4_s${s}${lv}; out=$HOME/MicroduckLab/vision-sim/data/stepG_cam4/s${s}${lv}
if [ "$lv" = L3 ]; then ERR=(ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03); else ERR=(); fi
mkdir -p $N/g
export DUCK_SIM_START=$($PY $N/e/start.py $s)
echo "start $DUCK_SIM_START level ${lv:-L1}"; df -h / | tail -1
[ -d $out ] && { echo "$out exists, not overwriting"; exit 1; }
[ -f $N/g/$tag.jsonl ] && { echo "$tag exists, not overwriting"; exit 1; }
export CAM_STAMP_LOG=$N/g/stamps_${tag}.txt; rm -f $CAM_STAMP_LOG $N/g/$tag.cam.txt
$N/restart_cam.sh 2>&1 | tail -1
$PY $D/log_cam2.py $out 0.12 &
$PY $N/g11/vmh_live.py $N/g/$tag.jsonl $CAM_STAMP_LOG $N/g/$tag.cam.txt 0.72 > $N/g/$tag.vmh.log 2>&1 &
echo '{"explore": true}' > $N/g/g_explore_c.json
env $ERR SLAM_MH=1 SLAM_SCALE=1 SLAM_MH_CAM=1 CAM_MH_LIVE=$N/g/$tag.cam.txt EXPLORE_LOOK=1 EXPLORE_TRY=1 LOG_TOF=1 EXPLORE=1 $HOME/MicroduckLab/nav_work/target_gc2/release/vnav-twin $N/g/g_explore_c.json $N/g/$tag.jsonl | grep -v "^goal" | tail -4
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
wait
cat $N/g/$tag.vmh.log; echo "== $tag: $(wc -l < $out/index.txt) frames, $(du -sh $out | cut -f1), $(wc -l < $N/g/$tag.cam.txt) camera rows"

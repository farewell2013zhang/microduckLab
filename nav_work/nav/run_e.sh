#!/bin/zsh
# run_e.sh SEED LEVEL [TAG]: step E run - explore from an empty map, start pose picked by SEED (e/start.py), error level 1/2/3.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
s=$1; L=$2; tag=ex_s${s}_L$L${3:+_$3}
case $L in
  1) E=() ;;
  2) E=(ODO_ERR=0.02,0.5) ;;
  3) E=(ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03) ;;
esac
export DUCK_SIM_START=$($PY $N/e/start.py $s)
echo "start $DUCK_SIM_START"
df -h / | tail -1
$N/restart_cam.sh 2>&1 | tail -1
echo '{"explore": true}' > $N/e/g_explore.json
env $E ${=XENV} EXPLORE=1 $HOME/MicroduckLab/vision-rs/target/release/vnav-twin $N/e/g_explore.json $N/e/$tag.jsonl | grep -v "^goal" | tail -3
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
echo "== explore seed $s level $L ${3:-}"

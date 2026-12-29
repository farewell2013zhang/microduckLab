#!/bin/zsh
# run_dx.sh SEED LEVEL MAPRUN [TAG]: step D on an EXPLORED map (step E run MAPRUN = .../ex_sX_LY_f1, its .jsonl.slam.grid + .h2w
# from eval_explore.py), goal seed SEED, error level 1/2/3; settings = v12 defaults (as the formal 19/20 runs).
N=/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav
D=$HOME/MicroduckLab/vision-sim/debug/design_054
PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
s=$1; L=$2; MR=$3; tag=nx_s${s}_L$L${4:+_$4}
case $L in
  1) E=() ;;
  2) E=(ODO_ERR=0.02,0.5) ;;
  3) E=(ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03) ;;
esac
M=$MR.jsonl.slam.grid; H=$MR.h2w
echo "map $M h2w $(cat $H)"
df -h / | tail -1
$N/restart_cam.sh 2>&1 | tail -1
env $E ${=XENV} NAV=1 MCL=$M MCL_H2W=$(cat $H) ROUTE=$M \
  $HOME/MicroduckLab/vision-rs/target/release/vnav-twin $N/g_s$s.json $N/e/$tag.jsonl | grep -c reached | sed 's/^/robot said reached: /'
cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1
echo "== explored-map step D seed $s level $L map $(basename $MR)"
$PY $D/eval_nav.py $N/e/$tag.jsonl $M $H $HOME/MicroduckLab/vision-sim/samples/design_054/$tag

#!/bin/zsh
# 17.38 local map window follows the robot (target_gc3): rerun the trials that walked off the old window + 2 controls
# re-run the NAV part of the step F tuning trials (maps s8/s9, L1 k1-10, L3 k1-5) from the same true start, the same
# MCL start (first MCL pose of the old run = the relocalised pose) and the same goals. Out f/prog3/nav_Q.jsonl.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
D=$HOME/MicroduckLab/vision-sim/debug/design_054; BIN=$HOME/MicroduckLab/nav_work/target_gc3/release/vnav-twin
cd $N
for f in f/nav_8k9.jsonl f/nav_9k4.jsonl f/nav_8k10.jsonl f/nav_8k1.jsonl f/nav_9k3.jsonl; do q=$(basename $f .jsonl | sed 's/nav_//'); m=${q%%k*}; suf=""; [[ $q == *L3 ]] && suf=L3
  [ -f f/prog3/nav_$q.jsonl ] && continue
  read S I <<< $($PY -c "
import json,math
for l in open('$f'):
    if l.startswith('{') and '\"sim_t\"' in l and l.find('\"mcl\": null')<0:
        r=json.loads(l); t=r['truth']; p=r['mcl']['pose']; print(f'{t[0]:.3f},{t[1]:.3f},{math.degrees(t[2]):.1f} {p[0]:.3f},{p[1]:.3f},{math.degrees(p[2]):.2f}'); break")
  export DUCK_SIM_START=$S; echo "== $q start $S init $I"; ./restart_cam.sh 2>&1 | tail -1
  M=g/gx4_s${m}${suf}.jsonl.slam.grid
  if [ -n "$suf" ]; then ERR=(ODO_ERR=0.05,2,1,0.02 TOF_ERR=0.03,0.05,0.03); else ERR=(); fi
  env $ERR GOAL_PROGRESS=1 NAV=1 MCL=$M MCL_H2W=$(cat g/gx4_s${m}${suf}.h2w) ROUTE=$M MCL_INIT=$I $BIN f/goals_$q.json f/prog3/nav_$q.jsonl | grep "^goal" | cut -c1-120
  cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1; cd $N
done
echo PROG3 DONE

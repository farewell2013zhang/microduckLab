#!/bin/zsh
# redo of the 10 formal L1 trials (2026-11-29): formal29.sh ran run_g4.sh without GV=4, so the L1 maps were written as
# gx_s29/30 + stepG_cam2 (renamed to gx4_ afterwards) and reloc found no map. The spins (g/gx4_s{m}k{k}.jsonl, stepG_cam4)
# are valid and reused; reloc.py is re-run on them; the twin is restarted at the spin's last TRUTH pose (where the robot
# was standing) and the nav part of run_f.sh runs unchanged.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
D=$HOME/MicroduckLab/vision-sim/debug/design_054; BIN=$HOME/MicroduckLab/nav_work/target_f/release/vnav-twin
cd $N
for m in 29 30; do for k in 1 2 3 4 5; do q=${m}k$k; L=f/logsF/f_${q}.log; mv $L f/logsF/f_${q}_nomap.log
 { R=$($PY g4/reloc.py $m $q 2>/dev/null | tail -1); echo "$R"
   init=$(echo "$R" | $PY -c "import json,sys; d=json.loads(sys.stdin.read()); print(d.get('mcl_init',''))")
   if [ -n "$init" ]; then
     export DUCK_SIM_START=$($PY -c "import json,math; r=[json.loads(l) for l in open('g/gx4_s$q.jsonl') if l.startswith('{\"d_odom')][-1]['truth']; print(f'{r[0]:.3f},{r[1]:.3f},{math.degrees(r[2]):.1f}')")
     echo "nav start (spin end truth) $DUCK_SIM_START"; ./restart_cam.sh 2>&1 | tail -1
     G=f/goals_$q.json
     echo "{\"goals\": [$(for i in 0 1 2; do $PY e/start.py $((100000*m+10*k+i)) | cut -d, -f1,2 | sed 's/^/[/;s/$/]/'; done | paste -sd, -)]}" > $G
     M=g/gx4_s$m.jsonl.slam.grid
     env NAV=1 MCL=$M MCL_H2W=$(cat g/gx4_s$m.h2w) ROUTE=$M MCL_INIT=$init $BIN $G f/nav_$q.jsonl | grep -c reached | sed 's/^/robot said reached: /'
     $PY $D/eval_nav.py f/nav_$q.jsonl $M g/gx4_s$m.h2w $HOME/MicroduckLab/vision-sim/samples/design_054/f_$q 2>&1 | tail -6
     cd $HOME/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1; cd $N
   fi; echo "== step F trial $q done"; } > $L 2>&1
 grep -h '"result"' $L >> f/formalL1.jsonl; echo "trial $q done"
done; done; echo REDO DONE

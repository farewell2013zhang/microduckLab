#!/bin/zsh
# t7i/sweep_i.sh TAG SRC OUT "ENV...": replay_i.py (output-only world prediction) + score_i.py, prints the H/I summary.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7i
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
env ${=4} $PY replay_i.py $1 $2 $3 && $PY score_i.py $1 aligned_Be7f$3 > logs/sc_$1$3.log 2>&1
$PY - $1 $3 <<'P'
import json,sys
L=open(f'logs/sc_{sys.argv[1]}{sys.argv[2]}.log').read().splitlines()
h=json.loads([l for l in L if l.startswith('H ')][0][2:]); I=json.loads([l for l in L if l.startswith('I ')][0][2:])
print(sys.argv[2], sys.argv[1], 'keptvis %.1f viswrong %.1f predok %.1f to_wrong %d bad %.1f' % (h['kept_vis_pct'], 100*h['vis_wrong_share'], 100*h['pred_correct_share'], h['to_wrong'], 100*h['bad_share']))
print('   after_on', {k[9:]: v for k, v in I.items() if k.startswith('after_on')}); print('   all', {k[4:]: v for k, v in I.items() if k.startswith('all')})
P

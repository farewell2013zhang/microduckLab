#!/bin/zsh
# t33/gate33.sh: 0-diff gate - rp29 with NET=Be7f and a NEW NETCACHE (cache-miss path rebuilds Be7f outputs) on t9b_l_s37 vs t29 c3c rows.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t29; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f $N/t33/logs/GATE.*
./rp29.sh g33 "NET=Be7f NETCACHE=$N/t33/cache_gate" t9b_l_s37 > $N/t33/logs/gate_rp.out 2>&1
grep -q "cache False" logs/trk_t9b_l_s37_g33.log || { echo "cache-miss path NOT taken" > $N/t33/logs/GATE.FAIL; exit 1; }
ls $N/t33/cache_gate/t9b_l_s37.done >/dev/null 2>&1 || { echo "no new cache written" > $N/t33/logs/GATE.FAIL; exit 1; }
r=$($PY cmp29.py out/t9b_l_s37.trk_rp_g33.jsonl out/t9b_l_s37.trk_rp_c3c.jsonl); echo "$r" > $N/t33/res/gate33.txt
echo "$r" | grep -q "diffs 0 " && echo "$r" > $N/t33/logs/GATE.DONE || echo "$r" > $N/t33/logs/GATE.FAIL

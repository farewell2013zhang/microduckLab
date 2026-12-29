#!/bin/zsh
# t66/q66c.sh: T66c chain (design 055 §116 follow-up), no decisions inside. (1) final untuned T66c (SHO=1: own-shadow removal on the OUTPUT
# mask only, carry = T65-style template) and T66bc (SHO=1 + DROPC + SHC) with q66f.sh; (2) mktab66c (T65s ref / T66 / T66c / T66bc);
# (3) carry check: T66c hold events == T66ns (no shadow step) hold events; (4) pictures: new false / major-spill frames vs T66, s310 boxes
# 66-69 and walker 102-106 T66 | T66c. Markers logs/Q66C.DONE | logs/Q66C.FAIL, log logs/q66c.log.
setopt nonomatch
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t66; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q66c.log
rm -f logs/Q66C.DONE logs/Q66C.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q66C.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
for x in "T66c:SHO=1" "T66bc:SHO=1,DROPC=1,SHC=1"; do
  VN=${x%%:*}; HPX=${x#*:}; chk
  ./q66f.sh "$HPX" $VN || fail final_$VN
  echo "final $VN done $(date)" >> $L
done
$PY mktab66c.py > logs/mktab66c.log 2>&1 || fail mktab
$PY -c "
import json
def ev(v):
    R = []
    for p in ('fresh59', 'sim1', 'sim2', 'dP', 'yard61'):
        for l in open(f'res/holdlogs/{v}_hold_{p}.jsonl'):
            d = json.loads(l); R.append((d.get('tag'), d.get('obj'), d.get('f0'), d.get('dir'), d.get('n'), d.get('why')))
    return R
a, b = ev('T66ns'), ev('T66c'); print('carry check T66c vs T66ns: events', len(a), len(b), 'identical', a == b, 'differ', sum(x != y for x, y in zip(a, b)))
" >> $L 2>&1
P=draw/c_probe; mkdir -p $P
{ $PY newwr66c.py T66 T66c $P
  $PY newwr66c.py T66c T66bc $P/bc
  $PY full66.py sim vs59rea_boxes_tile_cardboard_s310 64-70 out/final_T66/sim out/final_T66c/sim $P/s310_boxes_64_70_T66_vs_T66c.jpg T66 T66c
  $PY cmp65.py sim vs59rea_boxes_tile_cardboard_s310 64 71 1 out/final_T66/sim out/final_T66c/sim $P/s310_boxes_64_71_zoom_T66_vs_T66c.jpg T66 T66c
  $PY full66.py sim vs59rea_bedroom_carpet_walker_s310 100-107 out/final_T66/sim out/final_T66c/sim $P/s310_walker_100_107_T66_vs_T66c.jpg T66 T66c
  $PY cmp65.py sim vs59rea_hall_wood_window_s321 35 130 5 out/final_T66/sim out/final_T66c/sim $P/s321_35_130_shadow_T66_vs_T66c.jpg T66 T66c
  for d in out/final_T66/sim out/final_T66c/sim out/final_T66bc/sim; do for k in 0 3; do
    DK=$k $PY spill66.py sim $d vs59rea_hall_wood_window_s321 35 130; DK=$k $PY spill66.py sim $d vs59seq_carpet_rolling_s300 35 100; done; done
  for v in T66c T66bc; do $PY bgsum65.py out/final_$v; done; } > logs/c_probe.log 2>&1
echo "probes done $(date)" >> $L; chk
echo "DONE $(date)" > logs/Q66C.DONE; echo "DONE $(date)" >> $L

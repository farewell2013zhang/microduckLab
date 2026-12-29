#!/bin/zsh
# t29/q29a.sh: step 1 = ToF caches + c3m3 replay with T29LOG=1 (suffix lg) on the 12 tuning recs + full-length 0-diff check vs t28 c3c. Marker logs/Q29A.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t29; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "FAIL $1"; touch logs/Q29A.FAIL; exit 1; }
rm -f logs/Q29A.DONE logs/Q29A.FAIL
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk $free GB"
A="t9b_l_s37 t9b_l_s39 t9b_l_s42 t9f1_l_s37 t9f1_l_s39 t9f1_l_s42"; B="t9f2_l_s37 t9f2_l_s39 t9f2_l_s42 t9f12_l_s37 t9f12_l_s39 t9f12_l_s42"
$PY tof29.py ${=A} ${=B} > res/tof_recover.txt 2>&1 || fail tof
./rp29.sh lg "T29LOG=1" "$A" > logs/rp_lg_a.out 2>&1 & pa=$!
./rp29.sh lg "T29LOG=1" "$B" > logs/rp_lg_b.out 2>&1
wait $pa
grep -q "RP29 lg DONE" logs/rp_lg_a.out && grep -q "RP29 lg DONE" logs/rp_lg_b.out || fail replay
for t in ${=A} ${=B}; do echo "$t $($PY cmp29.py out/$t.trk_rp_lg.jsonl out/$t.trk_rp_c3c.jsonl)"; done > res/chk_lg.txt
grep -v "diffs 0 " res/chk_lg.txt && fail "row diffs"
echo "Q29A DONE $(date +%T)" > logs/Q29A.DONE; cat logs/Q29A.DONE

#!/bin/zsh
# t28/q28a.sh: step 1 = c3m3 + CHLOG (read-only) on the 12 tuning recs, 0-diff check vs t27 m3 rows (full length).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t28; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "FAIL $1"; touch logs/Q28A.FAIL; exit 1; }
rm -f logs/Q28A.DONE logs/Q28A.FAIL
T1="t9b_l_s37 t9b_l_s39 t9b_l_s42 t9f1_l_s37 t9f1_l_s39 t9f1_l_s42"; T2="t9f2_l_s37 t9f2_l_s39 t9f2_l_s42 t9f12_l_s37 t9f12_l_s39 t9f12_l_s42"
./rp28.sh c3c "CHLOG=1" "$T1" > logs/rp_c3c_a.out 2>&1 & pa=$!
./rp28.sh c3c "CHLOG=1" "$T2" > logs/rp_c3c_b.out 2>&1
wait $pa
grep -q "RP28 c3c DONE" logs/rp_c3c_a.out && grep -q "RP28 c3c DONE" logs/rp_c3c_b.out || fail replay
for T in ${=T1} ${=T2}; do echo "$T $($PY cmp28.py out/$T.trk_rp_c3c.jsonl ../t27/out/$T.trk_rp_m3.jsonl) len $(wc -l < out/$T.trk_rp_c3c.jsonl) $(wc -l < ../t27/out/$T.trk_rp_m3.jsonl)"; done > res/chk_c3c.txt
echo DONE; touch logs/Q28A.DONE

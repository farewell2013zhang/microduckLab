#!/bin/zsh
# t27/q27a.sh: step 1 run = c3r replay + MEMLOG (read-only log), 12 recs in 2 halves, then 0-diff vs t19 c3r rows.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t27
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q27A.FAIL; exit 1; }
rm -f logs/Q27A.DONE logs/Q27A.FAIL; df -h ~ | tail -1
A="t9b_l_s37 t9b_l_s39 t9b_l_s42 t9f1_l_s37 t9f1_l_s39 t9f1_l_s42"; B="t9f2_l_s37 t9f2_l_s39 t9f2_l_s42 t9f12_l_s37 t9f12_l_s39 t9f12_l_s42"
./rp27.sh c3m "MEMLOG=1" "$A" > logs/rp_c3m_a.out 2>&1 & pa=$!
./rp27.sh c3m "MEMLOG=1" "$B" > logs/rp_c3m_b.out 2>&1 & pb=$!
wait $pa; wait $pb
grep -q "RP27 c3m DONE" logs/rp_c3m_a.out && grep -q "RP27 c3m DONE" logs/rp_c3m_b.out || fail "replay"
TD=0; rm -f res/chk_c3m.txt
for t in ${=A} ${=B}; do l=$($PY cmp27.py out/$t.trk_rp_c3m.jsonl $N/t19/out/$t.trk_rp_c3r.jsonl); n1=$(wc -l < out/$t.trk_rp_c3m.jsonl); n2=$(wc -l < $N/t19/out/$t.trk_rp_c3r.jsonl)
  echo "$t $l lens $n1 $n2" >> res/chk_c3m.txt; d=$(echo $l | awk '{print $4}'); TD=$((TD + d)); [ $n1 -ne $n2 ] && TD=$((TD + 1)); done
echo "c3m (MEMLOG) vs t19 c3r total diffs $TD" | tee -a res/chk_c3m.txt; [ $TD -ne 0 ] && fail "c3m diffs $TD"
echo "Q27A DONE $(date +%T)" > logs/Q27A.DONE; cat logs/Q27A.DONE

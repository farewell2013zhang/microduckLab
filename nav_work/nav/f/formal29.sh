#!/bin/zsh
# step F formal validation (design 054 17.33, 2026-11-29): fresh seeds 29/30. Maps: GV4 explore at L3 and L1.
# Then live kidnap trials K=1..5 per map per level with the final reloc.py (17.32). One twin at a time.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 29 30; do ./run_g4L.sh $s > g/rec_s${s}L3.log 2>&1; tail -1 g/rec_s${s}L3.log; GV=4 ./run_g4.sh $s > g/rec_s$s.log 2>&1; tail -1 g/rec_s$s.log; df -h / | tail -1; done
for m in 29 30; do for k in 1 2 3 4 5; do
  ./run_fL.sh $m $k > f/logsF/f_${m}k${k}L3.log 2>&1; grep -h '"result"' f/logsF/f_${m}k${k}L3.log >> f/formalL3.jsonl
  ./run_f.sh $m $k > f/logsF/f_${m}k$k.log 2>&1; grep -h '"result"' f/logsF/f_${m}k$k.log >> f/formalL1.jsonl
  echo "trial $m:$k done"
done; done
echo FORMAL DONE

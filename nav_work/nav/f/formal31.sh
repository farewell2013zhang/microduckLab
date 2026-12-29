#!/bin/zsh
# formal validation 2026-11-29 (design 054 17.36): fresh seeds 31/32. Step E maps with the live camera Manhattan heading
# (run_g4c.sh) at L3 and L1; step F 5 live kidnaps per map and level (run_fL.sh / run_f.sh, reloc.py with UNKMAX 0.3).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
mkdir -p f/logsF31
for s in 31 32; do ./run_g4c.sh $s L3 > g/rec_s${s}L3.log 2>&1; tail -1 g/rec_s${s}L3.log; ./run_g4c.sh $s > g/rec_s$s.log 2>&1; tail -1 g/rec_s$s.log; df -h / | tail -1; done
for m in 31 32; do for k in 1 2 3 4 5; do
  ./run_fL.sh $m $k > f/logsF31/f_${m}k${k}L3.log 2>&1; grep -h '"result"' f/logsF31/f_${m}k${k}L3.log >> f/formal31L3.jsonl
  ./run_f.sh $m $k > f/logsF31/f_${m}k$k.log 2>&1; grep -h '"result"' f/logsF31/f_${m}k$k.log >> f/formal31L1.jsonl
  echo "trial $m:$k done"
done; done
echo FORMAL31 DONE

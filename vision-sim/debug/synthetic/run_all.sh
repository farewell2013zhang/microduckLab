#!/bin/zsh
# Every synthetic scene from reviews 1-3, one at a time. Prints the summary line of each.
P=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
D=/Users/samsung-pc/MicroduckLab/vision-sim/debug/synthetic
cd $D
for f in synd.py syn.py syn2.py; do echo "$f: still-cube mask frames $($P $f 2>&1 | grep -c 'seen')"; done
echo "synpos (target px per frame): $($P synpos.py | awk '{printf "%s ", $5}')"
cd review2
for c in 30,30,30 100,95,90 165,155,145 40,60,190; do echo "occ $c: $($P t_occ.py $c 2>&1 | tail -1)"; done
for c in 100,95,90 30,30,30; do echo "unc $c: still-cube mask frames $($P t_unc.py $c 2>&1 | awk '{for(i=1;i<=NF;i++) if($i=="mask" && $(i+1)+0>0) n++} END{print n+0}')"; done
echo "hide stop: $($P t_hide.py 6 stop 2>&1 | tail -1)"; echo "hide move: $($P t_hide.py 6 2>&1 | tail -1)"
for g in 10 20; do echo "near $g: $($P t_near.py $g 2>&1 | tail -1)"; done
for v in 1 2 3 6; do echo "slow $v: $($P t_slow.py $v 2>&1 | tail -1)"; done
cd ../review3
run(){ echo "$* => $($P "$@" 2>&1 | tail -1 | cut -c1-150)"; }
for e in 0.3 1; do run t_panc.py $e; run t_panc.py $e tex; done
for p in 2 4; do run t_par.py $p plain; run t_par.py $p tex; run t_par.py $p plain lost; done
for v in 6 16; do run t_unc4.py $v 40,60,190 16; done; run t_unc3.py 30
for v in 36 50; do run t_fast.py $v 12 30,30,30; done
run t_lock.py 0; run t_lock.py 40; run t_lock2.py 0; run t_lock2.py 22; run t_cross.py 6 0; run t_stop.py 3 0
run t_shadow.py band 6 0.6; run t_shadow.py cast 1 0.6; run t_shadow.py cast 6 0.6

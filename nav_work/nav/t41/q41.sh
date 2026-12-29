#!/bin/bash
# T41 final queue: variant v6 (defaults) on tuning 12, check old 12, sim held-out; ends with logs/q41.DONE / FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t41; P=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/q41.DONE logs/q41.FAIL; fail(){ echo "FAIL $1" >> logs/q41.log; touch logs/q41.FAIL; exit 1; }
chk(){ a=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$a" -ge 8 ] || fail "disk $a GB"; }
NEW="t9nb_l_s37 t9nb_l_s39 t9nb_l_s42 t9nf1_l_s37 t9nf1_l_s39 t9nf1_l_s42 t9nf2_l_s37 t9nf2_l_s39 t9nf2_l_s42 t9nf12_l_s37 t9nf12_l_s39 t9nf12_l_s42"
OLD="t9b_l_s37 t9b_l_s39 t9b_l_s42 t9f1_l_s37 t9f1_l_s39 t9f1_l_s42 t9f2_l_s37 t9f2_l_s39 t9f2_l_s42 t9f12_l_s37 t9f12_l_s39 t9f12_l_s42"
mkdir -p out/v6
for t in $NEW; do chk; $P lab41.py twin $t out/v6 >> logs/q41.log 2>&1 || fail $t; done
REDO=1 $P eval41.py v6 out/v6 $NEW > res/tab_v6_tune.txt 2>logs/q41.err || fail evaltune
mkdir -p out/v6old
for t in $OLD; do chk; $P lab41.py twin $t out/v6old >> logs/q41.log 2>&1 || fail $t; done
REDO=1 $P eval41.py v6old out/v6old $OLD > res/tab_v6_old.txt 2>>logs/q41.err || fail evalold
chk; $P sim41.py v6 simrec simreal photo style t13c long > res/tab_v6_sim.txt 2>>logs/q41.err || fail sim
touch logs/q41.DONE

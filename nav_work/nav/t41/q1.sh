#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t41; P=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/q1.DONE logs/q1.FAIL
for t in t9nb_l_s37 t9nf2_l_s42; do $P lab41.py twin $t out/v1 >> logs/q1.log 2>&1 || { touch logs/q1.FAIL; exit 1; }; done
$P eval41.py v1 out/v1 t9nb_l_s37 t9nf2_l_s42 >> logs/q1.log 2>&1 || { touch logs/q1.FAIL; exit 1; }
touch logs/q1.DONE

#!/bin/zsh
# t13b/conv_all.sh: convert each training recording (1002-1008) once its truth is written; 1009 is held out (not converted).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13b
for s in 1002 1003 1004 1005 1006 1007 1008; do
  until grep -q "frames" runs/truth_t13b_l_s$s.log 2>/dev/null; do sleep 20; done
  /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python conv_train.py t13b_l_s$s 2>&1 | tail -1
done
echo CONV DONE

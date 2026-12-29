#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13c
until grep -q "CONV DONE" conv_all.log; do sleep 30; done
./t13c_train.sh > train.out 2>&1

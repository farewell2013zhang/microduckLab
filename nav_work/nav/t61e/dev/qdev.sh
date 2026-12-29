#!/bin/zsh
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61e; cd $D; rm -f logs/QDEV.DONE logs/QDEV.FAIL
df -h / | tail -1 > logs/qdev.log
zsh dev/devrun.sh r1 >> logs/qdev.log 2>&1
zsh dev/rescore_r3.sh >> logs/qdev.log 2>&1
[ -s res/dev_r1.txt ] && [ -s res/dev_t61d_r3_rescored.txt ] && echo DONE > logs/QDEV.DONE || echo FAIL > logs/QDEV.FAIL

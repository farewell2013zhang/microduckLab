#!/bin/zsh
# t39/q39.sh: runs qA39 (twin) and qB39 (offline) side by side (2 processes max); marker t39/logs/Q39.DONE | Q39.FAIL.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N
rm -f t39/logs/Q39.DONE t39/logs/Q39.FAIL t39/logs/A.fail t39/logs/B.fail
./t39/qA39.sh > t39/logs/qA.log 2>&1 &
./t39/qB39.sh > t39/logs/qB.log 2>&1 &
wait
if [ -f t39/logs/A.ok ] && [ -f t39/logs/B.ok ]; then echo "DONE $(date)" > t39/logs/Q39.DONE; else echo "FAIL $(date)" > t39/logs/Q39.FAIL; fi

#!/bin/zsh
# t42/qt42.sh: tuning runs (seeds 248 250 251 252, unused > 246), arm t42u, FIXATE=45:20:4:1.6:0.25:3:6:turn:0.05, frames kept for clips
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t42
KEEPF=1 ./ql42.sh t42u "248 250 251 252" 45:20:4:1.6:0.25:3:6:turn:0.05 QT42 > logs/qt42.out 2>&1

#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t72
until [ -e logs/M72.DONE -o -e logs/M72.FAIL ]; do sleep 20; done
./q72p.sh

#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t47
rm -f logs/VM.DONE logs/VM.FAIL
if nice -n 10 /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python vmiss47.py > logs/vmiss47.log 2>&1; then touch logs/VM.DONE; else touch logs/VM.FAIL; fi

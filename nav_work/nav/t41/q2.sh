#!/bin/bash
# usage: q2.sh VAR "LAB41 json" TAG...
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t41; P=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
V=$1; J=$2; shift 2; mkdir -p out/$V; rm -f logs/$V.DONE logs/$V.FAIL
for t in "$@"; do LAB41="$J" $P lab41.py twin $t out/$V >> logs/$V.log 2>&1 || { touch logs/$V.FAIL; exit 1; }; done
REDO=1 $P eval41.py $V out/$V "$@" >> logs/$V.log 2>&1 || { touch logs/$V.FAIL; exit 1; }
touch logs/$V.DONE

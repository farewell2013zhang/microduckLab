#!/bin/zsh
# t65/qdev65.sh R HP: dev round R for T65 (HP) and T65c (HP + BGC=1) in sequence. Markers logs/QDEV65_R.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t65; R=$1; HPX=$2; rm -f logs/QDEV65_$R.DONE logs/QDEV65_$R.FAIL
./q65d.sh ${R} "$HPX" || { echo "FAIL $R $(date)" > logs/QDEV65_$R.FAIL; exit 1; }
./q65d.sh ${R}c "${HPX:+$HPX,}BGC=1" || { echo "FAIL ${R}c $(date)" > logs/QDEV65_$R.FAIL; exit 1; }
echo "DONE $(date)" > logs/QDEV65_$R.DONE

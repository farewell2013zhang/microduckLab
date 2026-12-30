#!/bin/zsh
# t67/qdev1.sh: dev r0 (T66c = SHO=1, identity check of hold67 with DH off) + dev r1 (T67 defaults SHO=1,DH=1). Markers logs/QDEV1.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t67; rm -f logs/QDEV1.DONE logs/QDEV1.FAIL
./q67d.sh r0 "SHO=1" > /dev/null 2>&1 || { echo "FAIL r0 $(date)" > logs/QDEV1.FAIL; exit 1; }
./q67d.sh r1 "SHO=1,DH=1" > /dev/null 2>&1 || { echo "FAIL r1 $(date)" > logs/QDEV1.FAIL; exit 1; }
echo "DONE $(date)" > logs/QDEV1.DONE

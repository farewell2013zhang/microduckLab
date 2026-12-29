#!/bin/zsh
# t65/qc65.sh: re-run of the final T65c (frame-key fix) + mktab65 + T65c probe picture. Markers logs/QC65.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t65; rm -f logs/QC65.DONE logs/QC65.FAIL; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -rf draw/*T65c_C12* res/sets/*T65c*
./q65f.sh "BGC=1" T65c || { echo "FAIL T65c $(date)" > logs/QC65.FAIL; exit 1; }
$PY mktab65.py > logs/mktab65.log 2>&1 || { echo "FAIL mktab $(date)" > logs/QC65.FAIL; exit 1; }
{ $PY cmp65.py sim vs59seq_carpet_rolling_s300 3 30 1 ../t61e/out/final/sim/main1/C12_S3+S4 out/final_T65c/sim draw/final_probe/s300_3_30_T61e_vs_T65c_snap.jpg T61e T65c; $PY bgsum65.py out/final_T65c; } > logs/final_probe_c.log 2>&1
echo "DONE $(date)" > logs/QC65.DONE

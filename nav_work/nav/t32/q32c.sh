#!/bin/zsh
# T32 step 1c: sim sanity (full res, 3 nets) on simrec (22) + first 20 t13c seqs, 2 lanes; then E-core timing (taskpolicy -b) on t9b_l_s39 NS=2 surface full + h50 (suffix _ecore).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t32
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "Q32C FAIL disk $free"; exit 1; }
lane() { local k=0; while read q; do k=$((k+1)); [ $((k % 2)) -ne $1 ] && continue; NS=2 $PY chk32sx.py $q surface,be7f,none > logs/chks_${q//\//_}.log 2>&1 || echo "FAILSEQ $q"; done < simseqs.txt; }
lane 0 & lane 1 & wait
n=$(grep -l 'CHK32 DONE' logs/chks_*.log | wc -l); echo "sim done $n $(date +%T)"
TSFX=_ecore NS=2 taskpolicy -b $PY chk32x.py t9b_l_s39 surface > logs/ecore_full.log 2>&1
SCALE=0.5 TSFX=_ecore NS=2 taskpolicy -b $PY chk32x.py t9b_l_s39 surface > logs/ecore_h50.log 2>&1
echo "ecore done $(date +%T)"
[ $n -ge 40 ] && echo Q32C DONE || echo Q32C FAIL

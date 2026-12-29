#!/bin/zsh
# T31a queue: (A) mover segmentation re-runs for datagen scenes (2 parallel) -> (B) c3 E || c3 S -> (C) c3m3 E || c3m3 S
# -> (D) tables (fin31, with twin c3r->m3 row), net sanity, example drawings. Marker logs/Q31A.DONE | logs/Q31A.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t31
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "FAIL $1 $(date +%T)"; touch logs/Q31A.FAIL; exit 1; }
dfck() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); echo "disk free ${free} GB $(date +%T)"; [ "$free" -lt 8 ] && fail "disk $free"; }
dfck
L=($($PY -c "
import sys; sys.path.insert(0,'.'); import sim31
print(' '.join(q.split('/')[1]+':'+q.split('/s')[-1] for d in ('photo','style','t13c') for q in sim31.seqs(d)))"))
echo "datagen scenes ${#L}"
segrun() { for x in "$@"; do $PY dgseg31.py ${x%%:*} ${x##*:} || return 1; done; }
H=$(( ${#L} / 2 ))
segrun ${L[1,$H]} > logs/seg_a.log 2>&1 & p1=$!
segrun ${L[$((H+1)),-1]} > logs/seg_b.log 2>&1 & p2=$!
wait $p1 || fail seg_a; wait $p2 || fail seg_b
echo "A seg done $(date +%T)"; rm -f /Users/samsung-pc/MicroduckLab/nav_work/nav/t31/dgtmp/s*.npz
dfck
./run31.sh c3 "" E > logs/run_c3_E.log 2>&1 & p1=$!
./run31.sh c3 "" S > logs/run_c3_S.log 2>&1 & p2=$!
wait $p1 || fail c3E; wait $p2 || fail c3S
echo "B c3 done $(date +%T)"
dfck
M3="MEARN=1 MFAIL=1 MUNK=1"
./run31.sh c3m3 "$M3" E > logs/run_c3m3_E.log 2>&1 & p1=$!
./run31.sh c3m3 "$M3" S > logs/run_c3m3_S.log 2>&1 & p2=$!
wait $p1 || fail m3E; wait $p2 || fail m3S
echo "C c3m3 done $(date +%T)"
$PY fin31.py c3 c3m3 E --twin c3r m3 > res/fin31_m3_E.txt 2>&1 || fail finE
$PY fin31.py c3 c3m3 S > res/fin31_m3_S.txt 2>&1 || fail finS
$PY net31.py E > logs/net31_E.log 2>&1 || fail netE
$PY net31.py S > logs/net31_S.log 2>&1 || fail netS
$PY net31.py examples E c3 > res/examples31.txt 2>&1 || fail ex
du -sh cache seg tex out sc > res/du31.txt
echo "D done $(date +%T)"; touch logs/Q31A.DONE

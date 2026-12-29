#!/bin/zsh
# t26c/qchk.sh: full-length sidecar replay checks on t9b_l_s37 (v3 vs offline t26b v3 rows; off vs offline c3r rows), 2 in parallel.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t26c; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
./chk26c.sh v3 "MSF=pc MSF_MASK=1 MSF_CAP=4 MSF_BOX=0.25 MSF_BIG=0.02 MSF_TEX=0.0586" &
./chk26c.sh off "" &
wait
{ echo "v3 replay vs offline t26b v3:"; $PY cmp26c.py chk/v3.jsonl $N/t26b/out/t9b_l_s37.trk_rp_v3.jsonl
  echo "off replay vs offline c3r (t19):"; $PY cmp26c.py chk/off.jsonl $N/t19/out/t9b_l_s37.trk_rp_c3r.jsonl; } > res/chk26c.txt 2>&1
echo QCHK DONE

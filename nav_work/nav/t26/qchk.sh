#!/bin/zsh
# t26/qchk.sh: 0-diff checks on t9b_l_s37 800 frames (flags off vs c3r; MSF=sf 0.6 vs MSF=pc mask off cap 0.6) + masked smoke runs.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t26; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
df -h ~ | tail -1
( ./chk26.sh off "" ; ./chk26.sh sf06 "MSF=sf SF_MAXDEG=0.6" ) &
( ./chk26.sh pc0 "MSF=pc MSF_MASK=0 MSF_CAP=0.6" ; ./chk26.sh m2 "MSF=pc MSF_MASK=1 MSF_CAP=2"; ./chk26.sh t2 "MSF=tile MSF_MASK=1 MSF_CAP=2" ) &
wait
{ echo "off vs c3r:"; $PY cmp26.py chk/out/t9b_l_s37.trk_rp_off.jsonl $N/t19/out/t9b_l_s37.trk_rp_c3r.jsonl 800
  echo "sf06 vs pc0:"; $PY cmp26.py chk/out/t9b_l_s37.trk_rp_sf06.jsonl chk/out/t9b_l_s37.trk_rp_pc0.jsonl
  for a in sf06 pc0 m2 t2; do echo "$a: $(grep SFSTAT logs/chk_$a.log)"; done; } > res/chk26.txt 2>&1
echo QCHK DONE > logs/QCHK.DONE

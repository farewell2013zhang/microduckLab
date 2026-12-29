#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t26b; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
df -h ~ | tail -1
M4="MSF=pc MSF_MASK=1 MSF_CAP=4"
( ./chk26b.sh off "" ; ./chk26b.sh m4 "$M4"; ./chk26b.sh v1 "$M4 MSF_SPLIT=1" ) &
( ./chk26b.sh m4l "$M4 MSF_LOGB=1"; ./chk26b.sh v2 "$M4 MSF_WT=$N/t26b/res/wt_dummy.json"; ./chk26b.sh v3 "$M4 MSF_BOX=0.25 MSF_TEX=0.05 MSF_LOGB=1" ) &
wait
{ echo "off vs c3r:"; $PY cmp26b.py chk/out/t9b_l_s37.trk_rp_off.jsonl $N/t19/out/t9b_l_s37.trk_rp_c3r.jsonl 800
  echo "m4 vs T26 m4:"; $PY cmp26b.py chk/out/t9b_l_s37.trk_rp_m4.jsonl $N/t26/out/t9b_l_s37.trk_rp_m4.jsonl 800
  echo "m4l vs m4:"; $PY cmp26b.py chk/out/t9b_l_s37.trk_rp_m4l.jsonl chk/out/t9b_l_s37.trk_rp_m4.jsonl
  for a in v1 v2 v3; do echo "$a vs m4: $($PY cmp26b.py chk/out/t9b_l_s37.trk_rp_$a.jsonl chk/out/t9b_l_s37.trk_rp_m4.jsonl)"; done
  for a in m4 v1 v2 v3; do echo "$a: $(grep SFSTAT logs/chk_$a.log)"; done; grep -l Traceback logs/chk_*.log; } > res/chk26b.txt 2>&1
echo QCHK DONE > logs/QCHK.DONE

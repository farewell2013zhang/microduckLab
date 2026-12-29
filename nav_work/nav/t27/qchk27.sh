#!/bin/zsh
# t27/qchk27.sh: full-length sidecar REPLAY checks on t9b_l_s37: m3 replay vs offline t27 m3 rows; off replay vs offline c3r (t19) rows.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t27; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
./chk27.sh m3 "MEARN=1 MFAIL=1 MUNK=1" &
./chk27.sh off "" &
wait
{ echo "m3 replay vs offline t27 m3:"; $PY cmpl27.py chk/m3.jsonl $N/t27/out/t9b_l_s37.trk_rp_m3.jsonl
  echo "off replay vs offline c3r (t19):"; $PY cmpl27.py chk/off.jsonl $N/t19/out/t9b_l_s37.trk_rp_c3r.jsonl; } > res/chk27.txt 2>&1
echo QCHK27 DONE

#!/bin/zsh
# t6s/diag_falls.sh: replay the local map at 3 times before each stairwell fall and draw it (t6s/diag/)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
B=/Users/samsung-pc/MicroduckLab/nav_work/target_t6s/release/t6s_mapreplay; PY=$HOME/MicroduckLab/.venvs/vision-sim/bin/python
for spec in t5c_l_s13:t5/runs:146.2,148.0,149.2 t5f_l_s12:t5b/runs:105.5,107.6,108.5 t5p_u_s8:t5b/runs:464.8,466.3,467.7 t5q2_u_s8:t5b/runs:405.8,411.2,413.5 t5q3_l_s8:t5b/runs:366.0,368.6,370.6; do
  IFS=: read tag dir ts <<< "$spec"
  $B $dir/$tag.jsonl $ts t6s/diag/$tag > /dev/null
  for t in ${(s:,:)ts}; do $PY t6s/draw_mapstate.py t6s/diag/${tag}_$t.json $dir/$tag.jsonl t6s/diag/${tag}_$t.png "$tag"; done
done

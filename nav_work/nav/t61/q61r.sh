#!/bin/zsh
# t61/q61r.sh: render + convert the 8 smooth-animal backyard sequences y61a..h (plan61 -> bk61 -> t60/conv60 with T60D=t61), ONE Blender slot.
# Markers logs/Q61R.DONE | logs/Q61R.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61; cd $D
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; BPY=/Users/samsung-pc/MicroduckLab/.venvs/blender/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 T60D=$D
L=logs/q61r.log; rm -f logs/Q61R.DONE logs/Q61R.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q61R.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
avail() { df -k / | tail -1 | awk '{print int($4/1048576)}'; }
echo "start $(date)" >> $L
for t in y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608; do
  [ $(avail) -lt 8 ] && fail "disk < 8 GB before $t"
  [ -f root/diag45/out/$t.cases45.json ] && continue
  echo "render $t start $(date)" >> $L
  $BPY $D/bk61.py $t 0 99999 $D/render/$t > logs/bk_$t.log 2>&1 || fail "render $t"
  grep -q "^DONE" logs/bk_$t.log || fail "render $t no DONE"
  $PY $N/t60/conv60.py $t $D/render/$t > logs/conv_$t.log 2>&1 || fail "conv $t"
  echo "render+conv $t done $(date) $(tail -1 logs/conv_$t.log)" >> $L
done
df -h / | tail -1 >> $L; du -sh root truth >> $L
echo "DONE $(date)" > logs/Q61R.DONE; echo "DONE $(date)" >> $L

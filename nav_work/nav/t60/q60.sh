#!/bin/zsh
# t60/q60.sh: T60 queue (design 055 section 106). Waits for T59 (t59/logs/Q59.DONE or Q59.FAIL), then, with at most 2 heavy processes:
#   1. render + convert the 8 backyard sequences (2 Blender slots: a c e g | b d f h; conv60 after each render, render PNGs deleted)
#   2. detector runs T47 / NEW x worker 0 / 1 on all 8 tags (chunk dir 'yard'), 2 at a time
#   3. scoring (score60, DRAW=1) per detector pooled + per sequence (no drawing), videos for NEW (one per sequence), video check
# Watchdog (after the T59 wait): no new / changed file under t60 for 30 min -> kill this queue's processes + FAIL. Markers logs/Q60.DONE | logs/Q60.FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t60; cd $D
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; BPY=/Users/samsung-pc/MicroduckLab/.venvs/blender/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
L=logs/q60.log; mkdir -p logs; rm -f logs/Q60.DONE logs/Q60.FAIL
TAGS=(y60a_l_s601 y60b_l_s602 y60c_l_s603 y60d_l_s604 y60e_l_s605 y60f_l_s606 y60g_l_s607 y60h_l_s608)
killall_() { pkill -f "t60/bk60.py"; pkill -f "t60/conv60.py"; pkill -f "t60/evalrun60.py"; pkill -f "t60/score60.py"; pkill -f "t60/video60.py"; }
fail() { echo "FAIL $* $(date)" >> logs/Q60.FAIL; echo "FAIL $* $(date)" >> $L; killall_; pkill -P $$; exit 1; }
trap '[ -f logs/Q60.DONE ] || [ -f logs/Q60.FAIL ] || { echo "FAIL unexpected exit $(date)" > logs/Q60.FAIL; killall_; }' EXIT
trap 'fail signal' INT TERM
echo "queue start $(date)" >> $L
while [ ! -f $N/t59/logs/Q59.DONE ] && [ ! -f $N/t59/logs/Q59.FAIL ]; do sleep 300; done
echo "T59 finished ($(ls $N/t59/logs/Q59.* | xargs -n1 basename)) $(date)" >> $L; df -h / | tail -1 >> $L
sleep 60; [ "$(pgrep -f 't59/evalrun59.py|t59/postset59.py|t59/rec59.sh' | wc -l | tr -d ' ')" = 0 ] || fail "T59 processes still running"
( trap - EXIT INT TERM; last=""; while sleep 120; do
    [ -f logs/Q60.DONE -o -f logs/Q60.FAIL ] && exit 0
    # heartbeat: one detector chunk is a whole 90 s sequence (~25 min without a file write): CPU time growing in a t60 worker counts as progress
    cur=$(ps -o time= -p $(pgrep -d, -f "t60/(bk60|conv60|evalrun60|score60|video60).py" || echo 1) 2>/dev/null | tr -d ' \n')
    [ -n "$cur" ] && [ "$cur" != "$last" ] && touch logs/heartbeat; last=$cur
    n=$(find $D/logs $D/out $D/res $D/draw $D/render $D/root $D/truth -newermt "-30 minutes" -type f 2>/dev/null | head -3 | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 30 min $(date)" >> logs/Q60.FAIL; killall_; kill $$; exit 1; }
  done ) &
WD=$!
avail() { df -k / | tail -1 | awk '{print int($4/1048576)}'; }
# ---- 1. render + convert
slot() {   # tags...
  for t in $@; do
    [ $(avail) -lt 4 ] && { echo "disk low before $t" >> $L; return 1; }
    if [ ! -f root/diag45/out/$t.cases45.json ]; then
      echo "render $t start $(date)" >> $L
      $BPY $D/bk60.py $t 0 99999 $D/render/$t > logs/bk_$t.log 2>&1 || { echo "render $t failed" >> $L; return 1; }
      grep -q "^DONE" logs/bk_$t.log || { echo "render $t no DONE" >> $L; return 1; }
      $PY $D/conv60.py $t $D/render/$t > logs/conv_$t.log 2>&1 || { echo "conv $t failed" >> $L; return 1; }
      echo "render+conv $t done $(date) $(tail -1 logs/conv_$t.log)" >> $L
    fi
  done
}
( trap - EXIT INT TERM; slot y60a_l_s601 y60c_l_s603 y60e_l_s605 y60g_l_s607 ) & R1=$!
( trap - EXIT INT TERM; slot y60b_l_s602 y60d_l_s604 y60f_l_s606 y60h_l_s608 ) & R2=$!
wait $R1; r1=$?; wait $R2; r2=$?
[ $r1 = 0 -a $r2 = 0 ] || fail "render slots r1=$r1 r2=$r2"
echo "render phase done $(date)" >> $L; df -h / | tail -1 >> $L; du -sh root truth >> $L
# ---- 2. detector runs (4 jobs, 2 at a time)
ev() { nice -n 10 $PY $D/evalrun60.py $1 $2 2 yard $TAGS > logs/ev_$1_$2.log 2>&1 || return 1; ls out/sets/yard/$1/*.fail >/dev/null 2>&1 && return 1; echo "eval $1 $2 done $(date)" >> $L; }
( trap - EXIT INT TERM; ev NEW 0 && ev T47 0 ) & E1=$!
( trap - EXIT INT TERM; ev NEW 1 && ev T47 1 ) & E2=$!
wait $E1; e1=$?; wait $E2; e2=$?
[ $e1 = 0 -a $e2 = 0 ] || fail "eval e1=$e1 e2=$e2"
echo "eval done $(date)" >> $L
# ---- 3. scoring, drawings, videos
for d in NEW T47; do
  DRAW=1 CDIR=yard nice -n 10 $PY $D/score60.py yard $d $TAGS > logs/score_yard_$d.log 2>&1 || fail "score $d"
done
echo "scoring done $(date)" >> $L
for t in $TAGS; do CDIR=yard nice -n 10 $PY $D/video60.py yard NEW $t >> logs/video_check.txt 2>&1 || fail "video $t"; done
kill $WD 2>/dev/null
df -h / | tail -1 >> $L; du -sh $D >> $L
echo "DONE $(date)" > logs/Q60.DONE; echo "DONE $(date)" >> $L

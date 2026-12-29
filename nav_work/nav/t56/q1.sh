#!/bin/zsh
# t56/q1.sh: T56 measurement queue. 2 workers, each: r56 (twin truth depth + visibility) -> m56 (flow vs truth) per tag;
# then a56 (tables -> res/t56.md) + d56 (drawings). Markers logs/Q1.DONE | logs/Q1.FAIL (trap; watchdog 30 min no new output).
setopt nonomatch
D=/Users/samsung-pc/MicroduckLab/nav_work/nav/t56; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
TPY=/Users/samsung-pc/MicroduckLab/repos/microduck_rl/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q1.DONE logs/Q1.FAIL; L=logs/q1.log; : > $L
fail() { [ -f logs/Q1.FAIL ] || echo "FAIL $* $(date)" > logs/Q1.FAIL; kill $WD 2>/dev/null; pkill -P $$ 2>/dev/null; pkill -f "t56/m56.py"; pkill -f "t56/r56.py"; exit 1; }
trap '[ -f logs/Q1.DONE ] || { [ -f logs/Q1.FAIL ] || echo "FAIL trap (unexpected exit) $(date)" > logs/Q1.FAIL; }; kill $WD 2>/dev/null' EXIT
trap 'fail signal' INT TERM HUP
ME=$$
( while kill -0 $ME 2>/dev/null; do sleep 120
    new=$(find logs scr res draw -type f -mmin -30 2>/dev/null | head -1)
    if [ -z "$new" ]; then echo "FAIL watchdog: no new output 30 min $(date)" > logs/Q1.FAIL; pkill -f "t56/m56.py"; pkill -f "t56/r56.py"; kill -TERM $ME; exit; fi
  done ) & WD=$!
st() { echo "$(date '+%F %T') $*" >> $L; df -h / | tail -1 >> $L; }
st "stage 1+2 truth + measurement (2 workers)"
: > logs/q1_fail.txt
w() { for t in "$@"; do
    [ -f scr/tr_$t.npz ] || $TPY $D/r56.py $t samp/$t.txt scr/tr_$t.npz > logs/r56_$t.log 2>&1 || { echo "FAIL r56 $t" >> logs/q1_fail.txt; continue; }
    [ -f scr/m_$t.pkl ] || nice -n 10 $PY $D/m56.py $t samp/$t.txt scr/tr_$t.npz scr/m_$t.pkl 800 > logs/m56_$t.log 2>&1 || echo "FAIL m56 $t" >> logs/q1_fail.txt
    echo "$(date '+%F %T') worker done $t" >> $L; done; }
( w t42v_l_s217 t54d_l_s275 t54a_l_s270 ) & p1=$!
( w t42v_l_s218 t54e_l_s276 t42v_l_s233 ) & p2=$!
wait $p1; wait $p2
[ -s logs/q1_fail.txt ] && fail "workers: $(cat logs/q1_fail.txt)"
st "stage 3 analysis + drawings"
$PY a56.py > logs/a56.out 2>&1 || fail a56
$PY d56.py > logs/d56.out 2>&1 || fail d56
st done; echo "DONE $(date)" > logs/Q1.DONE; kill $WD 2>/dev/null; exit 0

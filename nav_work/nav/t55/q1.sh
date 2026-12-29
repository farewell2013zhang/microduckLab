#!/bin/zsh
# t55/q1.sh: phase-1 probes (2 workers) -> summ55 -> res/phase1.md. Markers logs/Q1.DONE | logs/Q1.FAIL (trap; watchdog 30 min no new output).
setopt nonomatch
D=/Users/samsung-pc/MicroduckLab/nav_work/nav/t55; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q1.DONE logs/Q1.FAIL; L=logs/q1.log; : > $L
fail() { [ -f logs/Q1.FAIL ] || echo "FAIL $* $(date)" > logs/Q1.FAIL; kill $WD 2>/dev/null; pkill -f "t55/probe55.py|probe55.py" 2>/dev/null; exit 1; }
trap '[ -f logs/Q1.DONE ] || { [ -f logs/Q1.FAIL ] || echo "FAIL trap (unexpected exit) $(date)" > logs/Q1.FAIL; }; kill $WD 2>/dev/null' EXIT
trap 'fail signal' INT TERM HUP
ME=$$
( while kill -0 $ME 2>/dev/null; do sleep 120
    new=$(find logs out dev -type f -mmin -30 2>/dev/null | head -1)
    if [ -z "$new" ]; then echo "FAIL watchdog: no new output 30 min $(date)" > logs/Q1.FAIL; pkill -f probe55.py; kill -TERM $ME; exit; fi
  done ) & WD=$!
st() { echo "$(date '+%F %T') $*" >> $L; df -h / | tail -1 >> $L; }
st start
w1() { for w in "a3944 t42v_l_s217 3925 3965" "t140 t42v_l_s217 140 170" "t7440 t42v_l_s217 7440 7500" "t8826 t42v_l_s217 8826 8880"; do
  a=(${=w}); nice -n 19 $PY probe55.py $a > logs/probe_$a[1].out 2>&1 || return 1; done; }
w2() { for w in "b2280 t42v_l_s233 2280 2390" "c5746 t54a_l_s270 5746 5756" "u2612 t42v_l_s218 2612 2678" "u5255 t42v_l_s218 5255 5320" "u7278 t42v_l_s218 7278 7353"; do
  a=(${=w}); nice -n 19 $PY probe55.py $a > logs/probe_$a[1].out 2>&1 || return 1; done; }
( w1 ) & p1=$!; ( w2 ) & p2=$!
wait $p1 || fail w1; wait $p2 || fail w2
st "probes done"
$PY summ55.py > logs/summ55.out 2>&1 || fail summ
st done; echo "DONE $(date)" > logs/Q1.DONE; kill $WD 2>/dev/null; exit 0

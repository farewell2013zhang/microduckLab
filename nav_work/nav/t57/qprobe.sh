#!/bin/zsh
# t57/qprobe.sh: probe runs of the T57 variants on the 16 probe chunks (2 workers per variant), then prb57 table. Markers logs/QPROBE.DONE | logs/QPROBE.FAIL
setopt nonomatch
D=/Users/samsung-pc/MicroduckLab/nav_work/nav/t57; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MUJOCO_NUM_THREADS=1
export CHUNKS=t42v_l_s217:126,t42v_l_s217:3870,t42v_l_s217:8641,t42v_l_s218:2506,t42v_l_s233:2464,t42v_l_s233:7158,t42v_l_s233:7319,t42v_l_s233:10302,t42v_l_s233:2144,t42v_l_s233:9553,t54a_l_s270:5567,t54a_l_s270:6821,t54b_l_s271:1439,t54b_l_s271:1964,t54b_l_s271:5215,t54b_l_s271:8742
TAGS=(t42v_l_s217 t42v_l_s218 t42v_l_s233 t54a_l_s270 t54b_l_s271); VARS=(${=1:-V1 V1w V2 V3 V1+V3 V1+V2+V3})
rm -f logs/QPROBE.DONE logs/QPROBE.FAIL; L=logs/qprobe.log
PIDS=()
fail() { echo "FAIL $* $(date)" > logs/QPROBE.FAIL; for p in $PIDS; do pkill -P $p 2>/dev/null; kill $p 2>/dev/null; done; exit 1; }
trap 'fail trapped signal' INT TERM
( while sleep 120; do  # watchdog: no new log/output for 30 min -> kill the queue
    [ -f logs/QPROBE.DONE -o -f logs/QPROBE.FAIL ] && exit 0
    n=$(find logs out/sets/probe -newermt "-30 minutes" -type f 2>/dev/null | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 30 min $(date)" > logs/QPROBE.FAIL; pkill -f "evalrun57.py" ; kill $$; exit 1; }
  done ) &
WD=$!
df -h / | tail -1 > $L; date >> $L
for v in $VARS; do
  ( nice -n 19 $PY evalrun57.py $v 0 2 probe $TAGS > logs/probe_${v}_0.log 2>&1 ) & p1=$!; PIDS=($p1)
  ( nice -n 19 $PY evalrun57.py $v 1 2 probe $TAGS > logs/probe_${v}_1.log 2>&1 ) & p2=$!; PIDS+=($p2)
  wait $p1 || fail run $v; wait $p2 || fail run $v
  ls out/sets/probe/$v/*.fail >/dev/null 2>&1 && fail chunk $v
  echo "$v done $(date)" >> $L; df -h / | tail -1 >> $L
done
$PY prb57.py probe $VARS >> $L 2>&1 || fail prb
kill $WD 2>/dev/null
echo "DONE $(date)" > logs/QPROBE.DONE

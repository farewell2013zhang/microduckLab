#!/bin/zsh
# t54/q1.sh: PHASE 1 queue. stage 1 truth depth (twin python) for all sample frames; stage 2 memory build (2 workers);
# stage 3 metrics + depth visualisation + video check. Markers logs/Q1.DONE | logs/Q1.FAIL (trap; watchdog 30 min no new output).
setopt nonomatch
D=/Users/samsung-pc/MicroduckLab/nav_work/nav/t54; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
TPY=/Users/samsung-pc/MicroduckLab/repos/microduck_rl/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q1.DONE logs/Q1.FAIL; L=logs/q1.log; : > $L
fail() { [ -f logs/Q1.FAIL ] || echo "FAIL $* $(date)" > logs/Q1.FAIL; kill $WD 2>/dev/null; pkill -P $$ 2>/dev/null; exit 1; }
trap '[ -f logs/Q1.DONE ] || { [ -f logs/Q1.FAIL ] || echo "FAIL trap (unexpected exit) $(date)" > logs/Q1.FAIL; }; kill $WD 2>/dev/null' EXIT
trap 'fail signal' INT TERM HUP
ME=$$
( while kill -0 $ME 2>/dev/null; do sleep 120
    new=$(find logs out depth draw -type f -mmin -30 2>/dev/null | head -1)
    if [ -z "$new" ]; then echo "FAIL watchdog: no new output 30 min $(date)" > logs/Q1.FAIL; pkill -f "t54/build54.py"; kill -TERM $ME; exit; fi
  done ) & WD=$!
st() { echo "$(date '+%F %T') $*" >> $L; df -h / | tail -1 >> $L; }
mkdir -p depth out draw
st "stage 1 truth depth"
for t in t42v_l_s217 t42v_l_s218 t54d_l_s275 t54e_l_s276 t42v_l_s233 t54a_l_s270; do
  [ -f depth/$t.npz ] || $TPY rend54.py $t samp/$t.txt depth/$t.npz > logs/rend_$t.log 2>&1 || fail "rend $t"; done
st "stage 2 memory build"
b() { [ -f out/$1_$2_$3.samp.npz ] || nice -n 19 $PY $D/build54.py $1 $2 $3 3 samp/$1.txt > logs/build_$1_$2_$3.log 2>&1 || echo "FAIL build $1" >> logs/q1_fail.txt; }
: > logs/q1_fail.txt
( b t42v_l_s217 0 10585; b t54d_l_s275 0 10158; b t42v_l_s233 1300 2372 ) & p1=$!
( b t42v_l_s218 0 10606; b t54e_l_s276 0 10313; b t54a_l_s270 4700 5760 ) & p2=$!
wait $p1; wait $p2
[ -s logs/q1_fail.txt ] && fail "build: $(cat logs/q1_fail.txt)"
st "stage 3 metrics + visualisation"
$PY met54.py > logs/met54.out 2>&1 || fail met54
$PY viz54.py > logs/viz54.out 2>&1 || fail viz54
: > logs/video_check1.txt
for v in draw/*.mp4; do [ -f $v ] || continue
  c=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string -of csv=p=0 $v)
  e=$(ffmpeg -v error -i $v -f null - 2>&1 | wc -l | tr -d ' ')
  echo "$v $c decode_errors=$e" >> logs/video_check1.txt
  [[ $c == h264,avc1 && $e == 0 ]] || fail "video $v $c $e"
done
st done; echo "DONE $(date)" > logs/Q1.DONE; kill $WD 2>/dev/null; exit 0

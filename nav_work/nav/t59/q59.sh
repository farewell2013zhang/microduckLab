#!/bin/zsh
# t59/q59.sh: T59 queue (design 055 section 105). Two heavy slots at most:
#   slot 1: rec59.sh (4 twin recordings + post + 1 cm seg) -> twin prep (seg59fix, pose45, depth45, inside59, linkroot) -> eval jobs
#   slot 2: vision-sim conversion (vsim59) + linkroot -> eval jobs
#   eval jobs (claimed atomically from jobs/*.todo): T47 / NEW x worker 0 / 1 on sim (all 64 tags, chunk dir 'sim') and on the twin set
#   (chunk dir 'fresh59'; twin jobs appear when twin prep is done)
#   then scoring (postset59 per set, NODRAW pooled / per-recording, old truth twin lists, miss59), cmp59, video check.
# Watchdog: no new / changed file under t59 for 30 min -> kill everything of this queue + FAIL. rec59 has its own 150 s frame watchdog.
# Markers logs/Q59.DONE | logs/Q59.FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t59; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MUJOCO_NUM_THREADS=1
L=logs/q59.log; rm -f logs/Q59.DONE logs/Q59.FAIL logs/TWINPREP.* logs/SIMPREP.*
fail() { echo "FAIL $* $(date)" >> logs/Q59.FAIL; echo "FAIL $* $(date)" >> $L; pkill -f "t59/evalrun59.py"; pkill -f "t59/postset59.py"; pkill -f "t59/rec59.sh"; pkill -P $$; exit 1; }
trap '[ -f logs/Q59.DONE ] || [ -f logs/Q59.FAIL ] || { echo "FAIL unexpected exit $(date)" > logs/Q59.FAIL; pkill -f "t59/evalrun59.py"; pkill -f "t59/rec59.sh"; }' EXIT
trap 'fail signal' INT TERM
date > $L; df -h / | tail -1 >> $L
( trap - EXIT INT TERM; while sleep 120; do
    [ -f logs/Q59.DONE -o -f logs/Q59.FAIL ] && exit 0
    n=$(find $D/logs $D/out $D/res $D/draw $D/runs $D/seg $D/seg_fix $D/vsim $N/t34/runs -newermt "-30 minutes" -type f 2>/dev/null | head -5 | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 30 min $(date)" >> logs/Q59.FAIL; pkill -f "t59/evalrun59.py"; pkill -f "t59/postset59.py"; pkill -f "t59/rec59.sh"; pkill -f "release/vnav-twin"; kill $$; exit 1; }
  done ) &
WD=$!
TW=(t59a_l_s280 t59b_l_s281 t59c_l_s282 t59d_l_s283)
mkdir -p jobs; rm -f jobs/*
for d in T47 NEW; do for k in 0 1; do touch jobs/s_${d}_$k.todo; done; done
runjobs() {   # $1 slot name
  while true; do
    j=""
    for f in jobs/t_*.todo(N) jobs/s_*.todo(N); do mv $f ${f%.todo}.run 2>/dev/null && { j=${f:t:r}; break; }; done
    if [ -z "$j" ]; then
      [ -f logs/Q59.FAIL ] && return 1
      { [ -f logs/TWINPREP.DONE ] || [ -f logs/TWINPREP.FAIL ]; } && [ -z "$(ls jobs/*.todo 2>/dev/null)" ] && return 0
      sleep 60; continue
    fi
    p=(${(s:_:)j}); kind=$p[1]; det=$p[2]; k=$p[3]
    if [ $kind = s ]; then TAGS=($(cat logs/simtags.txt)); nm=sim; else TAGS=($TW); nm=fresh59; fi
    echo "$1 start $j $(date)" >> $L
    nice -n 10 $PY $D/evalrun59.py $det $k 2 $nm $TAGS > logs/ev_${j}.log 2>&1 || { echo "job $j failed" >> $L; touch jobs/$j.fail; return 1; }
    ls out/sets/$nm/$det/*.fail >/dev/null 2>&1 && { echo "chunk fail $j" >> $L; touch jobs/$j.fail; return 1; }
    mv jobs/$j.run jobs/$j.done; echo "$1 done $j $(date)" >> $L
  done
}
# ---- slot 2: sim conversion then jobs
( trap - EXIT INT TERM; for dom in seq held real photo_old photo_gen; do $PY $D/vsim59.py $dom >> logs/vsim59.log 2>&1 || { echo FAIL > logs/SIMPREP.FAIL; exit 1; }; done
  $PY $D/vsim59.py --list > logs/simlist.txt
  awk '{for(i=3;i<=NF;i++) print $i}' logs/simlist.txt | tr '\n' ' ' > logs/simtags.txt
  $PY $D/linkroot59.py $(cat logs/simtags.txt) >> $L 2>&1 || { echo FAIL > logs/SIMPREP.FAIL; exit 1; }
  echo DONE > logs/SIMPREP.DONE; echo "sim prep done $(date)" >> $L; df -h / | tail -1 >> $L
  runjobs slot2 ) & S2=$!
# ---- slot 1: recordings + twin prep then jobs
( trap - EXIT INT TERM; $D/rec59.sh "a:280 b:281 c:282 d:283" REC59 > logs/rec59.out 2>&1; [ -f logs/REC59.DONE ] || { echo FAIL > logs/TWINPREP.FAIL; exit 1; }
  echo "recordings done $(date)" >> $L; df -h / | tail -1 >> $L
  for t in $TW; do
    $PY $D/r59.py $D/seg59fix.py $t > logs/segfix_$t.log 2>&1 || { echo "FAIL segfix $t" > logs/TWINPREP.FAIL; exit 1; }
    ( trap - EXIT INT TERM; cd $N/diag45; for st in pose45 depth45; do HS=1 $PY $D/r59.py $st.py $t >> $D/logs/diag45_$t.log 2>&1 || exit 1; done ) || { echo "FAIL diag45 $t" > logs/TWINPREP.FAIL; exit 1; }
  done
  $PY $D/r59.py $D/inside59.py $TW > logs/inside59.log 2>&1 || { echo "FAIL inside" > logs/TWINPREP.FAIL; exit 1; }
  $PY $D/linkroot59.py $TW >> $L 2>&1 || { echo "FAIL link" > logs/TWINPREP.FAIL; exit 1; }
  for d in T47 NEW; do for k in 0 1; do touch jobs/t_${d}_$k.todo; done; done
  echo DONE > logs/TWINPREP.DONE; echo "twin prep done $(date)" >> $L
  while [ ! -f logs/SIMPREP.DONE ]; do [ -f logs/SIMPREP.FAIL ] && exit 1; sleep 30; done
  runjobs slot1 ) & S1=$!
wait $S1; r1=$?; wait $S2; r2=$?
[ -f logs/TWINPREP.FAIL ] && fail "twin prep: $(cat logs/TWINPREP.FAIL)"
[ -f logs/SIMPREP.FAIL ] && fail "sim prep"
[ $r1 = 0 -a $r2 = 0 ] || fail "slot failed r1=$r1 r2=$r2 $(ls jobs/*.fail 2>/dev/null)"
[ "$(ls jobs/*.done | wc -l | tr -d ' ')" = 8 ] || fail "not all 8 jobs done"
echo "eval done $(date)" >> $L; df -h / | tail -1 >> $L
# ---- scoring
SIM=($(cat logs/simtags.txt)); typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " logs/simlist.txt | cut -d' ' -f3-)"; done
SJ="["; add() { SJ="$SJ[\"$1\",\"$2\",$3,\"$4\"],"; }
ps() { local nm=$1 cd=$2 nd=$3; shift 3; for d in T47 NEW; do CDIR=$cd NODRAW=$nd nice -n 10 $PY $D/postset59.py $nm $d $@ > logs/post_${nm}_${d}_$nd.log 2>&1 || fail "post $nm $d"; done; }
ps fresh59 fresh59 0 $TW; add fresh59 fresh59 0 "twin fresh pooled (4 rec)"
CDIR=fresh59 $PY $D/miss59.py fresh59 $TW >> $L 2>&1 || fail miss fresh59
for d in T47 NEW; do TRUTH=old CDIR=fresh59 $PY $D/postset59.py fresh59 $d $TW > logs/post_fresh59_${d}_old.log 2>&1 || fail "post old $d"; done
for t in $TW; do ps fresh59_${t[4]} fresh59 1 $t; add fresh59_${t[4]} fresh59 1 "twin $t"; done
for dom in seq held real photo_old photo_gen; do
  T=(${=DOMT[$dom]}); ps sim_$dom sim 0 $T; add sim_$dom sim 0 "sim $dom (${#T} seq)"
  CDIR=sim $PY $D/miss59.py sim_$dom $T >> $L 2>&1 || fail miss $dom
done
ps simall sim 1 $SIM; add simall sim 1 "sim all pooled (${#SIM} seq)"
echo "${SJ%,}]" > res/sets59.json
$PY $D/cmp59.py > /dev/null 2>&1 || fail cmp
: > logs/video_check.txt
for v in draw/*/*.mp4(N); do
  info=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $v 2>&1)
  err=$(ffmpeg -v error -i $v -f null - 2>&1 | wc -l | tr -d ' ')
  echo "$v $info decode_errors $err" >> logs/video_check.txt
done
kill $WD 2>/dev/null
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q59.DONE

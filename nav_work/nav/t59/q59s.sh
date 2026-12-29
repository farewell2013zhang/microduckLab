#!/bin/zsh
# t59/q59s.sh = scoring part of q59.sh (resume after the first scoring FAIL: zsh "$SJ[" parsed as a subscript); fresh59 drawn post already done. Original header:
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
L=logs/q59.log; mv logs/Q59.FAIL logs/Q59.FAIL_first_scoring 2>/dev/null; rm -f logs/Q59.DONE
fail() { echo "FAIL $* $(date)" >> logs/Q59.FAIL; echo "FAIL $* $(date)" >> $L; pkill -f "t59/evalrun59.py"; pkill -f "t59/postset59.py"; pkill -f "t59/rec59.sh"; pkill -P $$; exit 1; }
trap '[ -f logs/Q59.DONE ] || [ -f logs/Q59.FAIL ] || { echo "FAIL unexpected exit $(date)" > logs/Q59.FAIL; pkill -f "t59/evalrun59.py"; pkill -f "t59/rec59.sh"; }' EXIT
trap 'fail signal' INT TERM
( trap - EXIT INT TERM; while sleep 120; do
    [ -f logs/Q59.DONE -o -f logs/Q59.FAIL ] && exit 0
    n=$(find $D/logs $D/res $D/draw -newermt "-30 minutes" -type f 2>/dev/null | head -5 | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 30 min $(date)" >> logs/Q59.FAIL; pkill -f "t59/postset59.py"; pkill -f "t59/miss59.py"; kill $$; exit 1; }
  done ) &
WD=$!
TW=(t59a_l_s280 t59b_l_s281 t59c_l_s282 t59d_l_s283)
echo "scoring resumed $(date)" >> $L
# ---- scoring
SIM=($(cat logs/simtags.txt)); typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " logs/simlist.txt | cut -d' ' -f3-)"; done
SJ="["; add() { SJ="${SJ}[\"$1\",\"$2\",$3,\"$4\"],"; }
ps() { local nm=$1 cd=$2 nd=$3; shift 3; for d in T47 NEW; do CDIR=$cd NODRAW=$nd nice -n 10 $PY $D/postset59.py $nm $d $@ > logs/post_${nm}_${d}_$nd.log 2>&1 || fail "post $nm $d"; done; }
add fresh59 fresh59 0 "twin fresh pooled (4 rec)"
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

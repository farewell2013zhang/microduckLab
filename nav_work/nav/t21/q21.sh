#!/bin/zsh
# t21/q21.sh: T21 phase-1 queue (all online runs + scoring). One twin at a time (run_t21.sh refuses a second twin).
# Arms (h2 online, MV=l, 600 s, shebang-fixed run_t21.sh = follow flags really on, REC=1, sidecar t18/trk_live17.py, TRUST_IMPL=py):
#   t21b = h2 (c3)            t21p = pre-T13a h2 (T11: F1 touch + APP A2, no TRUST/ACQ/SHOLD)
#   t21m = h2 + FOLLOW_DM=0.3:0 (margin only, no flip limit)   t21d = h2 + DEC=d:20:2 CONF=k:2:1 (T18 arm)
# Order: b,p on 130-137; then m,d on 130-133. After each run: post21 (truth v + v19), draw 2 longest wrong segs per type + 1 inv,
# delete recorded frames unless the run fell or scoring failed. At the end fin21.py -> res/fin_*.txt.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
one() {  # SEED ARM
  local s=$1 arm=$2; local tag=${arm}_l_s$s
  free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1)
  case $arm in
    t21b) C+=($C3) ;;
    t21p) ;;
    t21m) C+=($C3 FOLLOW_DM=0.3:0) ;;
    t21d) C+=($C3 DEC=d:20:2 CONF=k:2:1) ;;
  esac
  [ -f t21/runs/$tag.jsonl ] && { echo "$tag exists, skip"; return; }
  echo "$tag: env $C TAG=$arm ./t21/run_t21.sh $s   ($(date))" >> t21/RUNS.txt
  env $C TAG=$arm ./t21/run_t21.sh $s > t21/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t21/post21.sh $tag >> t21/logs/post.log 2>&1
  $PY t21/draw17.py live $arm 2 $tag >> t21/logs/draw_live.log 2>&1
  INV=1 $PY t21/draw17.py live $arm 1 $tag >> t21/logs/draw_live.log 2>&1
  grep -o '"dm":\[[0-9,]*\]' t21/runs/$tag.jsonl | tail -1 | sed "s/^/$tag /" >> t21/res/dm.txt
  fell=$(grep -cE "^\| $tag \| [1-9]" t21/runs/log_$tag.txt)
  inwhy=$(grep -c "\"$tag\"" t21/why_13l_live.json 2>/dev/null)
  if [ "$fell" = "0" ] && [ "$inwhy" != "0" ] && [ -f t21/frames_${tag}_live_v.npz ] && [ -f t21/truth/frames_${tag}_live_v19.npz ]; then rm -rf t21/runs/${tag}_frames t21/draw/draw_${tag}_live
  else echo "$tag: frames kept (fell=$fell or scoring missing)"; fi
}
[ "${Q1:-0}" = "1" ] && { one 130 t21b; echo Q1 DONE; exit 0; }
for s in 130 131 132 133 134 135 136 137; do one $s t21b; one $s t21p; done
for s in 130 131 132 133; do one $s t21m; one $s t21d; done
$PY t21/fin21.py 130,131,132,133,134,135,136,137 t21p > t21/res/fin_p.txt 2>&1
$PY t21/fin21.py 130,131,132,133 t21m t21d > t21/res/fin_md.txt 2>&1
echo Q21 DONE $(date)

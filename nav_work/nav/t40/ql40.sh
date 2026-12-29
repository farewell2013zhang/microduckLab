#!/bin/zsh
# t40/ql40.sh: online 24 pairs, BSCORE model_L 0.45 (arm t40g) vs T39 c3m3 baseline t34s (same live config, flag off = 0 diffs). Marker t40/logs/QL40.DONE|FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f t40/logs/QL40.DONE t40/logs/QL40.FAIL
fail() { echo "FAIL $* $(date)"; echo "$*" > t40/logs/QL40.FAIL; exit 1; }
S=(214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246); SC=$(echo $S | tr ' ' ',')
for s in $S; do
  tag=t40g_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] && { echo "$tag scored, skip"; continue; }
  [ -f t34/runs/$tag.jsonl ] && fail "$tag exists unscored"
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t34/trk_live34.py TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 MOVER_LOG=$N/t34/runs/$tag.mover.txt BSCORE=$N/t40/res/model_L.json:0.45)
  rm -f t34/runs/$tag.mover.txt
  echo "$tag: env $C TAG=t40g ./t34/run_t34.sh $s ($(date))" >> t40/RUNS_online.txt
  env $C TAG=t40g ./t34/run_t34.sh $s > t34/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t34/post34.sh $tag >> t40/logs/post34.log 2>&1
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] || fail "$tag no score"
  fell=$(grep -cE "^\| $tag \| [1-9]" t34/runs/log_$tag.txt)
  [ "$fell" = "0" ] && rm -rf t34/runs/${tag}_frames t34/draw/draw_${tag}_live || echo "$tag: frames kept (fell)"
done
FINB=t34s $PY t39/finl39.py $SC t40g > t40/res/finl40.txt 2>&1 || fail finl
echo "DONE $(date)" > t40/logs/QL40.DONE

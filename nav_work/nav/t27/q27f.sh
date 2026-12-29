#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q27F FAIL $* $(date)" | tee t27/logs/Q27F.FAIL; exit 1; }
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
M3=(MEARN=1 MFAIL=1 MUNK=1)
rm -f t27/logs/Q27F.DONE t27/logs/Q27F.FAIL
mkdir -p t27/truth/out t27/res t27/logs
one() {
  local s=$1 arm=$2; local tag=${arm}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=/Users/samsung-pc/MicroduckLab/nav_work/nav/t27/trk_live27.py $C3)
  [ $arm = t27v ] && C+=($M3)
  [ -f t27/runs/$tag.jsonl ] && { echo "$tag exists, skip"; return; }
  echo "$tag: env $C TAG=$arm ./t27/run_t27.sh $s   ($(date))" >> t27/RUNS.txt
  env $C TAG=$arm ./t27/run_t27.sh $s > t27/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t27/post21.sh $tag >> t27/logs/post.log 2>&1
  [ -f t27/truth/frames_${tag}_live_v19.npz ] || fail "$tag: no v19 score"
  [ -f t27/truth/out/$tag.score_live_v19_h.json ] || fail "$tag: no v19 score json"
  if [ $arm = t27b ]; then
    fell=$(grep -cE "^\| $tag \| [1-9]" t27/runs/log_$tag.txt)
    [ "$fell" = "0" ] && rm -rf t27/runs/${tag}_frames t27/draw/draw_${tag}_live || echo "$tag: frames kept (fell)"
  fi
}
S=(165 166 167 168 170 171 173 175 176 178 180 182)
for s in $S; do one $s t27b; one $s t27v; done
SC=$(echo $S | tr ' ' ',')
ALL=149,150,151,152,154,158,159,160,161,162,163,164,$SC
$PY t27/finl27b.py $SC t27v > t27/res/finl27b_new.txt 2>&1 || fail finnew
$PY t27/finl27b.py $ALL t27v > t27/res/finl27b_all.txt 2>&1 || fail finall
$PY t27/drawl27.py $SC > t27/res/drawl27b.txt 2>&1 || echo "draw failed (not fatal)"
for s in $S; do tag=t27v_l_s$s
  fell=$(grep -cE "^\| $tag \| [1-9]" t27/runs/log_$tag.txt)
  if [ "$fell" = "0" ]; then rm -rf t27/runs/${tag}_frames t27/draw/draw_${tag}_live; else echo "$tag: frames kept (fell)"; fi
done
df -h ~ | tail -1
echo "Q27F DONE $(date) NEW: $(grep RULE t27/res/finl27b_new.txt) ALL: $(grep RULE t27/res/finl27b_all.txt)" | tee t27/logs/Q27F.DONE

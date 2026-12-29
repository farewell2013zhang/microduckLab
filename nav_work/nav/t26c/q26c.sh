#!/bin/zsh
# t26c/q26c.sh: T26c queue. Waits for qchk (sidecar replay checks; both must be 0 diffs), then 8 paired online runs (seeds 139-145,147;
# 146 skipped: start 0.27 m from a no-go zone), arms t26cb = h2 c3 (trk_live26c MSF off) and t26cv = h2 c3 + t26b v3, setup as T21
# (run_t26c.sh = t21/run_t21.sh, all follow flags, REC=1, TRUST_IMPL=py, truth v19), then fin26c / draw26c / E-core timing / cleanup.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q26C FAIL $* $(date)"; exit 1; }
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
V3=(MSF=pc MSF_MASK=1 MSF_CAP=4 MSF_BOX=0.25 MSF_BIG=0.02 MSF_TEX=0.0586)
while ! grep -q "QCHK DONE" t26c/logs/qchk.out 2>/dev/null; do sleep 30; done
[ "$(grep -c 'diffs 0' t26c/res/chk26c.txt)" = "2" ] || fail "replay check not 0 diffs: $(tr '\n' ' ' < t26c/res/chk26c.txt)"
echo "checks OK: $(tr '\n' ' ' < t26c/res/chk26c.txt)"
one() {  # SEED ARM
  local s=$1 arm=$2; local tag=${arm}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=/Users/samsung-pc/MicroduckLab/nav_work/nav/t26c/trk_live26c.py $C3)
  [ $arm = t26cv ] && C+=($V3)
  [ -f t26c/runs/$tag.jsonl ] && { echo "$tag exists, skip"; return; }
  echo "$tag: env $C TAG=$arm ./t26c/run_t26c.sh $s   ($(date))" >> t26c/RUNS.txt
  env $C TAG=$arm ./t26c/run_t26c.sh $s > t26c/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t26c/post21.sh $tag >> t26c/logs/post.log 2>&1
  [ -f t26c/truth/frames_${tag}_live_v19.npz ] || fail "$tag: no v19 score (see t26c/runs/score19_$tag.log)"
  [ $arm = t26cv ] && { grep -q '"sf": \[' t26c/runs/$tag.live.jsonl || fail "$tag: v3 not active in the sidecar"; }
  [ $arm = t26cb ] && { grep -q '"sf": \[' t26c/runs/$tag.live.jsonl && fail "$tag: base has sf rows"; }
  grep -o '"dm":\[[0-9,]*\]' t26c/runs/$tag.jsonl | tail -1 | sed "s/^/$tag /" >> t26c/res/dm.txt
}
S=(139 140 141 142 143 144 145 147)
for s in $S; do one $s t26cb; one $s t26cv; done
SC=$(echo $S | tr ' ' ',')
$PY t26c/fin26c.py $SC t26cv > t26c/res/fin26c.txt 2>&1 || fail fin
$PY t26c/draw26c.py $SC > t26c/res/draw26c.txt 2>&1 || fail draw
(cd t26c && taskpolicy -b ./chk26c.sh ecore_v3 "MSF=pc MSF_MASK=1 MSF_CAP=4 MSF_BOX=0.25 MSF_BIG=0.02 MSF_TEX=0.0586" 1500) || fail ecore
$PY t26c/time26c.py > t26c/res/time26c.txt 2>&1 || fail time
for s in $S; do for a in t26cb t26cv; do tag=${a}_l_s$s
  fell=$(grep -cE "^\| $tag \| [1-9]" t26c/runs/log_$tag.txt)
  if [ "$fell" = "0" ]; then rm -rf t26c/runs/${tag}_frames t26c/draw/draw_${tag}_live; else echo "$tag: frames kept (fell)"; fi
done; done
rm -f t26c/chk/off.jsonl t26c/chk/smoke.jsonl
df -h ~ | tail -1
echo Q26C DONE $(date)

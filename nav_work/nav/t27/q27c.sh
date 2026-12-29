#!/bin/zsh
# t27/q27c.sh: T27 step 3 online. Waits for qchk27 (sidecar REPLAY checks; both must be 0 diffs), then 12 paired online runs on fresh
# seeds (149-152, 154, 158-164; 153 155 156 157 skipped: start < 0.3 m from a no-go zone), arms t27b = h2 c3 (trk_live27, T27 flags off) and
# t27v = h2 c3 + m3 (MEARN MFAIL MUNK); setup as T26c (run_t27.sh shebang line 1, all follow flags, REC=1, TRUST_IMPL=py, truth v19).
# Then finl27 (rule) / drawl27. Base-arm frames are KEPT (open-loop replay of m3 on them comes next); m3 frames deleted unless it fell.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q27C FAIL $* $(date)" | tee t27/logs/Q27C.FAIL; exit 1; }
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
M3=(MEARN=1 MFAIL=1 MUNK=1)
rm -f t27/logs/Q27C.DONE t27/logs/Q27C.FAIL
while ! grep -q "QCHK27 DONE" t27/logs/qchk27.out 2>/dev/null; do sleep 30; done
[ "$(grep -c 'diffs 0' t27/res/chk27.txt)" = "2" ] || fail "replay check not 0 diffs: $(tr '\n' ' ' < t27/res/chk27.txt)"
echo "checks OK: $(tr '\n' ' ' < t27/res/chk27.txt)"
one() {  # SEED ARM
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
  [ -f t27/truth/frames_${tag}_live_v19.npz ] || fail "$tag: no v19 score (see t27/runs/score19_$tag.log)"
}
S=(149 150 151 152 154 158 159 160 161 162 163 164)
for s in $S; do one $s t27b; one $s t27v; done
SC=$(echo $S | tr ' ' ',')
$PY t27/finl27.py $SC t27v > t27/res/finl27.txt 2>&1 || fail fin
$PY t27/drawl27.py $SC > t27/res/drawl27.txt 2>&1 || echo "draw failed (not fatal)"
for s in $S; do tag=t27v_l_s$s
  fell=$(grep -cE "^\| $tag \| [1-9]" t27/runs/log_$tag.txt)
  if [ "$fell" = "0" ]; then rm -rf t27/runs/${tag}_frames t27/draw/draw_${tag}_live; else echo "$tag: frames kept (fell)"; fi
done
rm -f t27/chk/off.jsonl t27/chk/smoke.jsonl
df -h ~ | tail -1
echo "Q27C DONE $(date) $(grep RULE t27/res/finl27.txt)" | tee t27/logs/Q27C.DONE

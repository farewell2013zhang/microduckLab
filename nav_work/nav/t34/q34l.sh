#!/bin/zsh
# t34/q34l.sh: T34 online non-inferiority check, arm tv5 (SMEM=5 SMV=v SMTOF=1) vs c3m3, 24 fresh pairs on the T29 seeds/movers/order.
# Gates (full-length REPLAY t9b_l_s37 with trk_live34): flags off vs t28 c3c (c3m3) rows; tv5 vs offline t34 rp_tv5 rows (+ SM log equal).
# Then 24 pairs t34b = c3m3, t34v = c3m3 + tv5 (one twin at a time, b then v per seed as T29), post34 + ana34l per run, prune v frames,
# finl34 (T34 rule) / segl34 / drawl34 / tml34 / ana34l --sum, frames deleted. Marker logs/Q34L.DONE | logs/Q34L.FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q34L FAIL $* $(date)" | tee t34/logs/Q34L.FAIL; exit 1; }
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
M3=(MEARN=1 MFAIL=1 MUNK=1)
V=(SMEM=5 SMV=v SMTOF=1)
rm -f t34/logs/Q34L.DONE t34/logs/Q34L.FAIL
mkdir -p t34/truth/out t34/res t34/logs t34/runs t34/draw t34/chk
echo "Q34L start $(date)"; df -h ~ | tail -1
# ---- gates
if [ ! -f t34/res/chkl34.txt ] || [ "$(grep -c 'diffs 0$' t34/res/chkl34.txt)" != "3" ]; then
  (cd t34 && ./chkl34.sh off "MEARN=1 MFAIL=1 MUNK=1") &
  (cd t34 && ./chkl34.sh tv5 "MEARN=1 MFAIL=1 MUNK=1 SMEM=5 SMV=v SMTOF=1") &
  wait
  { echo "off (c3m3) live replay vs offline t28 c3c:"; $PY t29/cmpl29.py t34/chk/off.jsonl t28/out/t9b_l_s37.trk_rp_c3c.jsonl
    echo "tv5 live replay (live ToF rows) vs offline t34 rp_tv5:"; $PY t29/cmpl29.py t34/chk/tv5.jsonl t34/out/t9b_l_s37.trk_rp_tv5.jsonl
    echo "tv5 SM log live replay vs offline:"; $PY -c "
import json
a={r['i']:r['s'] for r in map(json.loads,open('t34/chk/tv5.jsonl.sm.jsonl'))}; b={r['i']:r['s'] for r in map(json.loads,open('t34/out/t9b_l_s37.sm_rp_tv5.jsonl'))}
print('SM rows', len(a), len(b), 'diffs', sum(a.get(k)!=b.get(k) for k in set(a)|set(b)))"; } > t34/res/chkl34.txt 2>&1
  cat t34/res/chkl34.txt
  [ "$(grep -c 'rows 10597 .* diffs 0$' t34/res/chkl34.txt)" = "2" ] && [ "$(grep -c 'SM rows .* diffs 0$' t34/res/chkl34.txt)" = "1" ] || fail "replay gates not all 0 diffs (res/chkl34.txt)"
fi
echo "GATES OK $(date)"
# ---- online pairs
S=(214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246)
SC=$(echo $S | tr ' ' ',')
one() {
  local s=$1 arm=$2; local tag=${arm}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t34/trk_live34.py $C3 $M3)
  [ $arm = t34v ] && C+=($V)
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] && { echo "$tag scored, skip"; return; }
  [ -f t34/runs/$tag.jsonl ] && fail "$tag exists unscored (look at runs/log_$tag.txt)"
  echo "$tag: env $C TAG=$arm ./t34/run_t34.sh $s   ($(date))" >> t34/RUNS.txt
  env $C TAG=$arm ./t34/run_t34.sh $s > t34/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t34/post34.sh $tag >> t34/logs/post.log 2>&1
  [ -f t34/truth/frames_${tag}_live_v19.npz ] || fail "$tag: no v19 score"
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] || fail "$tag: no v19 score json"
  if [ $arm = t34v ]; then $PY t34/ana34l.py $tag --draw >> t34/logs/ana.log 2>&1 || echo "ana34l $tag failed (not fatal)"
  else $PY t34/ana34l.py $tag >> t34/logs/ana.log 2>&1 || echo "ana34l $tag failed (not fatal)"; fi
  if [ $arm = t34b ]; then
    fell=$(grep -cE "^\| $tag \| [1-9]" t34/runs/log_$tag.txt)
    [ "$fell" = "0" ] && rm -rf t34/runs/${tag}_frames t34/draw/draw_${tag}_live || echo "$tag: frames kept (fell)"
  else
    $PY t34/prune34.py $SC >> t34/logs/prune.log 2>&1 || echo "prune failed (not fatal)"
  fi
}
for s in $S; do one $s t34b; one $s t34v; done
$PY t34/finl34.py $SC t34v > t34/res/finl34.txt 2>&1 || fail fin
$PY t34/segl34.py $SC > t34/res/segl34.txt 2>&1 || echo "segl failed (not fatal)"
$PY t34/drawl34.py $SC > t34/res/drawl34.txt 2>&1 || echo "draw failed (not fatal)"
$PY t34/tml34.py $SC > t34/res/tml34.txt 2>&1 || echo "timing failed (not fatal)"
$PY t34/ana34l.py --sum $SC > t34/res/anal34.txt 2>&1 || echo "ana sum failed (not fatal)"
for s in $S; do tag=t34v_l_s$s
  fell=$(grep -cE "^\| $tag \| [1-9]" t34/runs/log_$tag.txt)
  if [ "$fell" = "0" ]; then rm -rf t34/runs/${tag}_frames t34/draw/draw_${tag}_live; else echo "$tag: frames kept (fell)"; fi
done
df -h ~ | tail -1
echo "Q34L DONE $(date) $(grep RULE t34/res/finl34.txt)" | tee t34/logs/Q34L.DONE

#!/bin/zsh
# t29/q29d.sh: T29 step 3 online for arm tof. Gates (full-length REPLAY t9b_l_s37 with trk_live29): tof (TOFV, live ToF rows released up to
# frame sim_t + 0.02) vs offline t29 rp_tof rows; flags off vs t28 c3c (c3m3) rows; offline trk_r29 tof re-run (trust29 fr29 change) vs rp_tof.
# All 3 must be 0 diffs. Then E-core timing (taskpolicy -b, 3000 fr, c3m3 vs tof), then 24 online pairs t29b = c3m3, t29v = c3m3 + tof.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q29D FAIL $* $(date)" | tee t29/logs/Q29D.FAIL; exit 1; }
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
M3=(MEARN=1 MFAIL=1 MUNK=1)
V=(TOFV=0.6931:0.6931:0:3)
rm -f t29/logs/Q29D.DONE t29/logs/Q29D.FAIL
mkdir -p t29/truth/out t29/res t29/logs t29/runs t29/draw t29/chk
echo "Q29D start $(date)"; df -h ~ | tail -1
# ---- gates
(cd t29 && ./chk29.sh tof "MEARN=1 MFAIL=1 MUNK=1 TOFV=0.6931:0.6931:0:3") &
(cd t29 && ./chk29.sh off "MEARN=1 MFAIL=1 MUNK=1") &
wait
(cd t29 && env VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real MEARN=1 MFAIL=1 MUNK=1 TOFV=0.6931:0.6931:0:3 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r29.py t9b_l_s37 $N/t9/runs rk_tof > logs/trk_rk_tof.log 2>&1; echo "offline rk_tof rc=$?")
{ echo "tof live replay (live ToF rows) vs offline t29 rp_tof:"; $PY t29/cmpl29.py t29/chk/tof.jsonl t29/out/t9b_l_s37.trk_rp_tof.jsonl
  echo "off (c3m3) live replay vs offline t28 c3c:"; $PY t29/cmpl29.py t29/chk/off.jsonl t28/out/t9b_l_s37.trk_rp_c3c.jsonl
  echo "offline tof re-run (trust29 with fr29 hook) vs t29 rp_tof:"; $PY t29/cmpl29.py t29/out/t9b_l_s37.trk_rk_tof.jsonl t29/out/t9b_l_s37.trk_rp_tof.jsonl; } > t29/res/chk29.txt 2>&1
cat t29/res/chk29.txt
[ "$(grep -c 'rows 10597 .* diffs 0$' t29/res/chk29.txt)" = "3" ] || fail "replay checks not all 0 diffs (res/chk29.txt)"
echo "GATES OK $(date)"
# ---- E-core proxy timing (sequential)
(cd t29 && taskpolicy -b ./chk29.sh tm_c3 "MEARN=1 MFAIL=1 MUNK=1" 3000 && taskpolicy -b ./chk29.sh tm_tof "MEARN=1 MFAIL=1 MUNK=1 TOFV=0.6931:0.6931:0:3" 3000)
$PY t29/tm29.py t29/chk/tm_c3.jsonl t29/chk/tm_tof.jsonl > t29/res/time29d.txt 2>&1; cat t29/res/time29d.txt
# ---- online pairs
S=(214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246)
SC=$(echo $S | tr ' ' ',')
one() {
  local s=$1 arm=$2; local tag=${arm}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t29/trk_live29.py $C3 $M3)
  [ $arm = t29v ] && C+=($V)
  [ -f t29/runs/$tag.jsonl ] && { echo "$tag exists, skip"; return; }
  echo "$tag: env $C TAG=$arm ./t29/run_t29.sh $s   ($(date))" >> t29/RUNS.txt
  env $C TAG=$arm ./t29/run_t29.sh $s > t29/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t29/post21.sh $tag >> t29/logs/post.log 2>&1
  [ -f t29/truth/frames_${tag}_live_v19.npz ] || fail "$tag: no v19 score"
  [ -f t29/truth/out/$tag.score_live_v19_h.json ] || fail "$tag: no v19 score json"
  if [ $arm = t29b ]; then
    fell=$(grep -cE "^\| $tag \| [1-9]" t29/runs/log_$tag.txt)
    [ "$fell" = "0" ] && rm -rf t29/runs/${tag}_frames t29/draw/draw_${tag}_live || echo "$tag: frames kept (fell)"
  else
    $PY t29/prune29.py $SC >> t29/logs/prune.log 2>&1 || echo "prune failed (not fatal)"
  fi
}
for s in $S; do one $s t29b; one $s t29v; done
$PY t29/finl29.py $SC t29v > t29/res/finl29.txt 2>&1 || fail fin
$PY t29/segl29.py $SC > t29/res/segl29.txt 2>&1 || echo "segl failed (not fatal)"
$PY t29/drawl29.py $SC > t29/res/drawl29.txt 2>&1 || echo "draw failed (not fatal)"
$PY t29/tml29.py $SC > t29/res/tml29.txt 2>&1 || echo "timing failed (not fatal)"
for s in $S; do tag=t29v_l_s$s
  fell=$(grep -cE "^\| $tag \| [1-9]" t29/runs/log_$tag.txt)
  if [ "$fell" = "0" ]; then rm -rf t29/runs/${tag}_frames t29/draw/draw_${tag}_live; else echo "$tag: frames kept (fell)"; fi
done
df -h ~ | tail -1
echo "Q29D DONE $(date) $(grep RULE t29/res/finl29.txt)" | tee t29/logs/Q29D.DONE

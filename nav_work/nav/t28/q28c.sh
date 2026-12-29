#!/bin/zsh
# t28/q28c.sh: T28 step 3 online. Gates: full-length REPLAY t9b_l_s37 (trk_live28 CSC=0.3 CSCK=loro vs offline rp_s3 rows; flags off vs t27 m3 rows)
# + offline trk_r28 s3 re-run vs rp_s3 rows (trust28 rel_now change). Then 24 online pairs t28b = c3m3, t28v = c3m3 + CSC=0.3 CSCK=all.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q28C FAIL $* $(date)" | tee t28/logs/Q28C.FAIL; exit 1; }
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
M3=(MEARN=1 MFAIL=1 MUNK=1)
S3=(CSC=0.3 CSCK=all)
rm -f t28/logs/Q28C.DONE t28/logs/Q28C.FAIL
mkdir -p t28/truth/out t28/res t28/logs t28/runs t28/draw t28/chk
echo "Q28C start $(date)"; df -h ~ | tail -1
# ---- gates
(cd t28 && ./chk28.sh s3 "MEARN=1 MFAIL=1 MUNK=1 CSC=0.3 CSCK=loro") &
(cd t28 && ./chk28.sh off "MEARN=1 MFAIL=1 MUNK=1") &
(cd t28 && env VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real MEARN=1 MFAIL=1 MUNK=1 CSC=0.3 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r28.py t9b_l_s37 $N/t9/runs rk_s3 > logs/trk_rk_s3.log 2>&1; echo "offline rk_s3 rc=$?")
wait
{ echo "s3 (CSCK=loro) live replay vs offline t28 rp_s3:"; $PY t28/cmpl28.py t28/chk/s3.jsonl t28/out/t9b_l_s37.trk_rp_s3.jsonl
  echo "off (c3m3) live replay vs offline t27 m3:"; $PY t28/cmpl28.py t28/chk/off.jsonl t27/out/t9b_l_s37.trk_rp_m3.jsonl
  echo "offline s3 re-run (trust28 with rel_now) vs t28 rp_s3:"; $PY t28/cmpl28.py t28/out/t9b_l_s37.trk_rk_s3.jsonl t28/out/t9b_l_s37.trk_rp_s3.jsonl; } > t28/res/chk28.txt 2>&1
cat t28/res/chk28.txt
[ "$(grep -c 'rows 10597 .* diffs 0$' t28/res/chk28.txt)" = "3" ] || fail "replay checks not all 0 diffs (res/chk28.txt)"
echo "GATES OK $(date)"
# ---- online pairs
one() {
  local s=$1 arm=$2; local tag=${arm}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t28/trk_live28.py $C3 $M3)
  [ $arm = t28v ] && C+=($S3)
  [ -f t28/runs/$tag.jsonl ] && { echo "$tag exists, skip"; return; }
  echo "$tag: env $C TAG=$arm ./t28/run_t28.sh $s   ($(date))" >> t28/RUNS.txt
  env $C TAG=$arm ./t28/run_t28.sh $s > t28/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t28/post21.sh $tag >> t28/logs/post.log 2>&1
  [ -f t28/truth/frames_${tag}_live_v19.npz ] || fail "$tag: no v19 score"
  [ -f t28/truth/out/$tag.score_live_v19_h.json ] || fail "$tag: no v19 score json"
  if [ $arm = t28b ]; then
    fell=$(grep -cE "^\| $tag \| [1-9]" t28/runs/log_$tag.txt)
    [ "$fell" = "0" ] && rm -rf t28/runs/${tag}_frames t28/draw/draw_${tag}_live || echo "$tag: frames kept (fell)"
  fi
}
S=(183 185 186 187 188 189 191 193 194 195 196 197 198 199 202 203 204 205 206 208 209 211 212 213)
for s in $S; do one $s t28b; one $s t28v; done
SC=$(echo $S | tr ' ' ',')
$PY t28/finl28.py $SC t28v > t28/res/finl28.txt 2>&1 || fail fin
$PY t28/drawl28.py $SC > t28/res/drawl28.txt 2>&1 || echo "draw failed (not fatal)"
$PY t28/tml28.py $SC > t28/res/tml28.txt 2>&1 || echo "timing failed (not fatal)"
for s in $S; do tag=t28v_l_s$s
  fell=$(grep -cE "^\| $tag \| [1-9]" t28/runs/log_$tag.txt)
  if [ "$fell" = "0" ]; then rm -rf t28/runs/${tag}_frames t28/draw/draw_${tag}_live; else echo "$tag: frames kept (fell)"; fi
done
df -h ~ | tail -1
echo "Q28C DONE $(date) $(grep RULE t28/res/finl28.txt)" | tee t28/logs/Q28C.DONE

#!/bin/zsh
# t39/qA39.sh: T39 twin worker. (1) 12 re-recordings t9n{b,f1,f2,f12}_l_s{37,39,42} with the smooth mover (t39/run_t39.sh, configs as
# t9/batch_t9.sh); (2) waits for t39/res/select.txt (qB39 grid on the old 12); live replay gate of the chosen TURNDEF; (3) 24 online pairs on
# the T34 seeds: t34s = c3m3, t34t = c3m3 + TURNDEF (one twin at a time, s then t per seed), smooth mover with MOVER_LOG, post34, frames
# deleted unless a fall; finl39 summary. Markers t39/logs/A.ok | A.fail.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "qA FAIL $* $(date)"; touch t39/logs/A.fail; exit 1; }
diskok() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"; }
echo "qA start $(date)"
for s in 37 39 42; do for a in b f1 f2 f12; do
  tag=t9n${a}_l_s$s; [ -f t39/logs/rec_$tag.ok ] && continue
  diskok; while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3)
  case $a in f1) C+=(FIX=epi:mean:0.1:touch=0.03);; f2) C+=(REAL_AIM=bbox);; f12) C+=(FIX=epi:mean:0.1:touch=0.03 REAL_AIM=bbox);; esac
  [ -f t39/runs/$tag.jsonl ] && fail "$tag exists without ok marker"
  echo "$tag: env $C TAG=t9n$a ./t39/run_t39.sh $s ($(date))" >> t39/RUNS.txt
  env $C TAG=t9n$a ./t39/run_t39.sh $s > t39/runs/log_$tag.txt 2>&1
  [ -s t39/runs/$tag.jsonl ] && [ -s t39/runs/$tag.mover.txt ] || fail "$tag: no rows or mover log"
  touch t39/logs/rec_$tag.ok; echo "rec $tag done $(date +%T) free ${free}G"
done; done
echo "RECORDINGS DONE $(date)"
until [ -f t39/res/select.txt ]; do [ -f t39/logs/B.fail ] && fail "qB failed before select"; sleep 60; done
ARM=$(awk '{print $1}' t39/res/select.txt); SPEC=$(awk '{print $2}' t39/res/select.txt); echo "selected $ARM $SPEC"
# live gate: trk_live34 REPLAY of t9b_l_s37 with TURNDEF vs the offline rows of the same arm (not fatal, logged)
(cd t34 && ./chkl34.sh t39$ARM "MEARN=1 MFAIL=1 MUNK=1 TURNDEF=$SPEC") && $PY t29/cmpl29.py t34/chk/t39$ARM.jsonl t28/out/t9b_l_s37.trk_rp_$ARM.jsonl > t39/res/chkl39.txt 2>&1
cat t39/res/chkl39.txt | tail -2
S=(214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246); SC=$(echo $S | tr ' ' ',')
one() {
  local s=$1 arm=$2; local tag=${arm}_l_s$s
  diskok; while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t34/trk_live34.py TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 MOVER_LOG=$N/t34/runs/$tag.mover.txt)
  [ $arm = t34t ] && C+=(TURNDEF=$SPEC)
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] && { echo "$tag scored, skip"; return; }
  [ -f t34/runs/$tag.jsonl ] && fail "$tag exists unscored"
  rm -f $N/t34/runs/$tag.mover.txt
  echo "$tag: env $C TAG=$arm ./t34/run_t34.sh $s ($(date))" >> t39/RUNS.txt
  env $C TAG=$arm ./t34/run_t34.sh $s > t34/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ./t34/post34.sh $tag >> t39/logs/post34.log 2>&1
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] || fail "$tag: no v19 score json"
  fell=$(grep -cE "^\| $tag \| [1-9]" t34/runs/log_$tag.txt)
  [ "$fell" = "0" ] && rm -rf t34/runs/${tag}_frames t34/draw/draw_${tag}_live || echo "$tag: frames kept (fell)"
}
for s in $S; do one $s t34s; one $s t34t; done
FINB=t34s $PY t39/finl39.py $SC t34t > t39/res/finl39.txt 2>&1 || fail finl39
touch t39/logs/A.ok; echo "qA DONE $(date)"

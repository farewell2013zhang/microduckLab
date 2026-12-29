#!/bin/zsh
# t42b/ql42b.sh ARM "SEEDS" FIXATE_SPEC BAN42B_SPEC MARK: copy of t42/ql42.sh + BAN42B (T42b spot ban). Orig: t42/ql42.sh ARM "SEEDS" FIXATE_SPEC MARK: online twin runs of arm ARM (FIXATE=SPEC sidecar + FOLLOW_FIXATE=1, binary target_t42), same live
# config as T39 baseline t34s (c3m3). Copy of t40/ql40.sh. Marker t42b/logs/MARK.DONE|FAIL. Frames deleted after scoring unless the run fell.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
A=$1; S=(${=2}); SPEC=$3; BB=$4; M=$5
rm -f t42b/logs/$M.DONE t42b/logs/$M.FAIL
fail() { echo "FAIL $* $(date)"; echo "$*" > t42b/logs/$M.FAIL; exit 1; }
for s in $S; do
  tag=${A}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] && { echo "$tag scored, skip"; continue; }
  [ -f t34/runs/$tag.jsonl ] && fail "$tag exists unscored"
  [ -f t34/mover_l_s$s.json ] || cp t29/mover_l_s$s.json t34/mover_l_s$s.json 2>/dev/null
  [ -f t34/mover_l_s$s.json ] || fail "$tag no mover file (t29/mover_l_s$s.json missing)"
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t34/trk_live34.py TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 MOVER_LOG=$N/t34/runs/$tag.mover.txt BIN=target_t42 FOLLOW_FIXATE=1 FIXATE=$SPEC BAN42B=$BB)
  rm -f t34/runs/$tag.mover.txt
  echo "$tag: env $C TAG=$A ./t34/run_t34.sh $s ($(date)) load $(uptime | sed 's/.*averages: //') t41 $(pgrep -f 'lab41.py|sim41.py|eval41.py' | wc -l)" >> t42b/RUNS_online.txt
  SK=$HOME/.cache/duck-sim/duck-a.sock; ST=t42b/logs/.start_$M; touch $ST
  env $C TAG=$A ./t34/run_t34.sh $s > t34/runs/log_$tag.txt 2>&1 &
  RP=$!; up=0
  for i in {1..60}; do [ -S $SK ] && [ -n "$(find $SK -newer $ST 2>/dev/null)" ] && { up=1; break; }; kill -0 $RP 2>/dev/null || break; sleep 1; done
  if [ $up = 0 ] && kill -0 $RP 2>/dev/null; then
    pkill -P $RP; kill $RP; pkill -f "t34/trk_live34.py"; pkill -f "release/vnav-twin"; pkill -f "mjlab_microduck.sim.body_server"
    fail "$tag twin socket not up within 60 s"
  fi
  wait $RP
  echo "done $tag $(date +%T) free ${free}G"
  ./t34/post34.sh $tag >> t42b/logs/post34.log 2>&1
  [ -f t34/truth/out/$tag.score_live_v19_h.json ] || fail "$tag no score"
  [ "${PRUNE:-0}" = "1" ] && $PY t42b/clip42g.py --prune $tag >> t42b/logs/prune.log 2>&1
  fell=$(grep -cE "^\| $tag \| [1-9]" t34/runs/log_$tag.txt)
  [ "$fell" = "0" ] && [ "${KEEPF:-0}" = "0" ] && rm -rf t34/runs/${tag}_frames t34/draw/draw_${tag}_live || echo "$tag: frames kept (fell=$fell keep=${KEEPF:-0})"
done
echo "DONE $(date)" > t42b/logs/$M.DONE

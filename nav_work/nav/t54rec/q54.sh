#!/bin/zsh
# t54rec/q54.sh "TAGLETTER:SEED ..." MARK : record (online twin, same config as the t42v s217/s218/s233 recordings) + post (sync, truth, truth19) + 1 cm truth seg
# for each entry; files first land in t34/runs, t34/truth (new tag names only), then are MOVED to t54rec/runs, t54rec/truth, t54rec/seg. Marker logs/MARK.DONE|FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=$N/t54rec; M=$2; rm -f $L/logs/$M.DONE $L/logs/$M.FAIL
trap '[ -f $L/logs/$M.DONE ] || [ -f $L/logs/$M.FAIL ] || echo "FAIL unexpected exit $(date)" > $L/logs/$M.FAIL' EXIT
fail() { echo "FAIL $* $(date)" > $L/logs/$M.FAIL; echo "FAIL $*"; exit 1; }
mkdir -p $L/runs $L/seg $L/truth
for e in ${=1}; do
  p=(${(s.:.)e}); A=t54${p[1]}; s=${p[2]}; mode=${p[3]:-normal}; tag=${A}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 6 ] && fail "disk low ${free}G before $tag"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  [ -f t34/runs/$tag.jsonl ] && fail "$tag exists"
  [ -f t34/mover_l_s$s.json ] || fail "no mover json $s"
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=${XS:-600} FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t34/trk_live34.py TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 MOVER_LOG=$N/t34/runs/$tag.mover.txt BIN=target_t42 FOLLOW_FIXATE=1 FIXATE=45:20:4:1.6:0.25:3:6:turn:0.05)
  XTRA=()
  if [ "$mode" != normal ]; then   # STILL / PEER: no follow, no tracker sidecar, robot stands, head by STILL54 (binary target_t54)
    C=(FOLLOW=0 MV=l EXPLORE_S=${XS:-600} REC=1 MOVER_LOG=$N/t34/runs/$tag.mover.txt BIN=target_t54 STILL54=$mode)
  fi
  rm -f t34/runs/$tag.mover.txt
  echo "$tag: env $C TAG=$A ./t34/run_t34.sh $s ($(date)) free ${free}G" >> $L/RUNS_online.txt
  # watchdogs: no frame within 150 s (sim did not come up) or total run time > 3 x EXPLORE_S + 900 s -> kill everything of this run (the queue then FAILs on the frame count)
  killrun() { pkill -f "run_t34.sh $s"; pkill -f "$tag"; pkill -f "release/vnav-twin"; echo "killed $1 $(date)" > $L/logs/hang_$tag; }
  ( sleep 150; [ "$(ls t34/runs/${tag}_frames 2>/dev/null | wc -l)" -lt 5 ] && killrun nosim ) & w1=$!
  ( sleep $(( ${XS:-600} * 3 + 900 )); killrun timeout ) & w2=$!
  env $C TAG=$A ./t34/run_t34.sh $s > t34/runs/log_$tag.txt 2>&1
  kill $w1 $w2 2>/dev/null
  [ -f $L/logs/hang_$tag ] && { cd ~/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1; cd $N; fail "$tag hung: $(cat $L/logs/hang_$tag)"; }
  echo "recorded $tag $(date +%T)"
  # the twin must be gone
  pgrep -f "release/vnav-twin" >/dev/null && { pkill -f "release/vnav-twin"; sleep 3; }
  nf=$(ls t34/runs/${tag}_frames/*.jpg 2>/dev/null | wc -l); [ "$nf" -gt $(( ${XS:-600} * 12 )) ] || fail "$tag only $nf frames"
  if [ "$mode" = normal ]; then
    ( cd t34; $PY sync_17.py $tag > runs/sync_$tag.log 2>&1 && $PY truth_17.py $tag > runs/truth_$tag.log 2>&1 && $PY conv_17.py $tag > runs/conv_$tag.log 2>&1 ) || fail "$tag sync/truth/conv"
    ( cd t34; $PY truth21.py $tag > runs/truth19_$tag.log 2>&1 ) || fail "$tag truth19"
  else
    ( cd t34; $PY sync_17.py $tag > runs/sync_$tag.log 2>&1 ); $PY $L/truth54lite.py $tag > $L/logs/truth_$tag.log 2>&1 || fail "$tag truth54lite"
  fi
  [ -f t34/truth/$tag.truth19.npz ] || fail "$tag no truth19"
  SEG44_ZNEAR_M=0.01 $PY $L/seg54.py $tag > $L/logs/seg_$tag.log 2>&1 || fail "$tag seg"
  [ -f $L/seg/$tag.seg44.npz ] || fail "$tag no seg"
  # move into t54rec
  mkdir -p $L/runs
  for f in t34/runs/${tag}* t34/runs/*_${tag}.* t34/runs/*_${tag}_* t34/runs/t4fail_${tag}; do [ -e "$f" ] && mv "$f" $L/runs/; done
  mv t34/truth/$tag.truth19.npz $L/truth/
  echo "$tag post done $(date) free $(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')G" >> $L/logs/$M.log
done
echo "DONE $(date)" > $L/logs/$M.DONE

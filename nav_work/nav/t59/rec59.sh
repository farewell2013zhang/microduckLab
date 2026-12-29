#!/bin/zsh
# t59/rec59.sh "LETTER:SEED[:mode] ..." MARK : T59 fresh twin recordings = t54rec/q54.sh (same online config, binary target_t42 for normal runs)
# + continuous frame watchdog (no new frame for 150 s while recording -> kill + FAIL) + shape-aware 1 cm truth seg (t59/r59.py + render44).
# Files land in t34/runs, t34/truth (new tags t59X_l_sSEED only), are MOVED to t59/runs, t59/truth, t59/seg, then symlinked back
# (t34/runs, t53/runs, t34/truth, seg44/seg, t53/seg) under the same new names so the existing tools find them (as t53d did for t54rec).
# Marker t59/logs/MARK.DONE | MARK.FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=$N/t59; M=$2; rm -f $L/logs/$M.DONE $L/logs/$M.FAIL
trap '[ -f $L/logs/$M.DONE ] || [ -f $L/logs/$M.FAIL ] || echo "FAIL unexpected exit $(date)" > $L/logs/$M.FAIL' EXIT
fail() { echo "FAIL $* $(date)" > $L/logs/$M.FAIL; echo "FAIL $*"; exit 1; }
lnk() { [ -e $2 -o -L $2 ] || ln -s $1 $2; }
for e in ${=1}; do
  p=(${(s.:.)e}); A=t59${p[1]}; s=${p[2]}; mode=${p[3]:-normal}; tag=${A}_l_s$s
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 6 ] && fail "disk low ${free}G before $tag"
  while pgrep -f "release/vnav-twin" >/dev/null; do sleep 20; done
  [ -e t34/runs/$tag.jsonl -o -e $L/runs/$tag.jsonl ] && fail "$tag exists"
  [ -f t34/mover_l_s$s.json ] || fail "no mover json $s"
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=${XS:-600} FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c TRUST_IMPL=py REC=1 TRK_LIVE=$N/t34/trk_live34.py TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 MOVER_LOG=$N/t34/runs/$tag.mover.txt BIN=target_t42 FOLLOW_FIXATE=1 FIXATE=45:20:4:1.6:0.25:3:6:turn:0.05)
  rm -f t34/runs/$tag.mover.txt
  echo "$tag: env $C TAG=$A ./t34/run_t34.sh $s ($(date)) free ${free}G" >> $L/RUNS_online.txt
  killrun() { pkill -f "run_t34.sh $s"; pkill -f "$tag"; pkill -f "release/vnav-twin"; echo "killed $1 $(date)" > $L/logs/hang_$tag; }
  # watchdog: frame count must grow every 150 s (first check 150 s after start); hard cap 3 x EXPLORE_S + 900 s
  ( trap - EXIT; last=-1; sleep 150
    while true; do
      nf=$(ls t34/runs/${tag}_frames 2>/dev/null | wc -l | tr -d ' ')
      [ -f $L/logs/recdone_$tag ] && exit 0
      [ "$nf" -le "$last" ] && { killrun noframe150s; exit 0; }
      last=$nf; sleep 150
    done ) & w1=$!
  ( trap - EXIT; sleep $(( ${XS:-600} * 3 + 900 )); killrun timeout ) & w2=$!
  env $C TAG=$A ./t34/run_t34.sh $s > t34/runs/log_$tag.txt 2>&1
  touch $L/logs/recdone_$tag; kill $w1 $w2 2>/dev/null
  [ -f $L/logs/hang_$tag ] && { cd ~/MicroduckLab/repos/microduck && PATH=$HOME/.cargo/bin:$PATH scripts/duck-sim down >/dev/null 2>&1; cd $N; fail "$tag hung: $(cat $L/logs/hang_$tag)"; }
  echo "recorded $tag $(date +%T)" >> $L/logs/$M.log
  pgrep -f "release/vnav-twin" >/dev/null && { pkill -f "release/vnav-twin"; sleep 3; }
  nf=$(ls t34/runs/${tag}_frames/ 2>/dev/null | grep -c jpg); [ "$nf" -gt $(( ${XS:-600} * 12 )) ] || fail "$tag only $nf frames"
  ( cd t34; $PY sync_17.py $tag > runs/sync_$tag.log 2>&1 && $PY truth_17.py $tag > runs/truth_$tag.log 2>&1 && $PY conv_17.py $tag > runs/conv_$tag.log 2>&1 ) || fail "$tag sync/truth/conv"
  ( cd t34; $PY truth21.py $tag > runs/truth19_$tag.log 2>&1 ) || fail "$tag truth19"
  [ -f t34/truth/$tag.truth19.npz ] || fail "$tag no truth19"
  SEG44_ZNEAR_M=0.01 $PY $L/r59.py $L/seg59.py $tag > $L/logs/seg_$tag.log 2>&1 || fail "$tag seg"
  [ -f $L/seg/$tag.seg44.npz ] || fail "$tag no seg"
  for f in t34/runs/${tag}* t34/runs/*_${tag}.* t34/runs/*_${tag}_* t34/runs/t4fail_${tag}; do [ -e "$f" -a ! -L "$f" ] && mv "$f" $L/runs/; done
  mv t34/truth/$tag.truth19.npz $L/truth/
  for f in $L/runs/${tag}* $L/runs/*_${tag}.* $L/runs/*_${tag}_*; do [ -e $f ] && { lnk $f $N/t34/runs/${f:t}; lnk $f $N/t53/runs/${f:t}; }; done
  lnk $L/truth/$tag.truth19.npz $N/t34/truth/$tag.truth19.npz
  lnk $L/seg/$tag.seg44.npz $N/seg44/seg/$tag.seg44.npz; lnk $L/seg/$tag.seg44.npz $N/t53/seg/$tag.seg44.npz
  echo "$tag post done $(date) free $(df -g /System/Volumes/Data | tail -1 | awk '{print $4}')G" >> $L/logs/$M.log
done
echo "DONE $(date)" > $L/logs/$M.DONE

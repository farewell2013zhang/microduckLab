#!/bin/zsh
# figure_job.sh VARIANT WORLD SEED: the one-colour walking figure (design 039) with a tracker variant
#   base: baseline 039; net: net tracker (Bb, in-between evidence, ROI); netref: net + colour-region refinement
P=~/MicroduckLab/.venvs/vision-sim/bin/python
cd ~/MicroduckLab/vision-sim
J=debug/design_042/jobs
export STILL_PX=1 TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2,pieces2,layers,precise,regionpaths,detectalways,waitbest,lightodds,still1px,trailedge,fastest
v=$1; w=$2; sd=$3
case $v in
  net) export LITE=1 LITE_NET=Bb NET_MID=1 NET_ROI=1;;
  netref) export LITE=1 LITE_NET=Bb NET_MID=1 NET_ROI=1 NET_REFINE=1;;
  net4b) export LITE=1 LITE_NET=Bb NET_MID=1;;
  nettrim) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2;;
  netconn) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1;;
  netspan) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1;;
  netdisp) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_DISP=1;;
  netpatch) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1;;
  netalike) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1;;
  netsplit) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_SPLIT=1;;
  netfmov) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=1;;
  netfmov2) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2;;
  netnojump) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_NOJUMP=1 NET_ACQMOV=1;;
  netnojump2) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_NOJUMP=2 NET_ACQMOV=1;;
  netbgin) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_BGIN=1;;
  netcoast) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_BGIN=1 NET_SWMOV=1 NET_COAST=1;;
  netst2) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_BGIN=1 NET_SWMOV=1 NET_COAST=1 NET_SEETHRU=2;;
  netst2p) export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_BGIN=1 NET_SWMOV=1 NET_COAST=1 NET_SEETHRU=2 NET_PTSWITH=1;;
  netst2d) export LITE=1 LITE_NET=Bd NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_BGIN=1 NET_SWMOV=1 NET_COAST=1 NET_SEETHRU=2;;
esac
out=data/fig_$v; log=$J/logs/fig_${v}_${w}_s${sd}.log
[[ -f $out/${w}_s${sd}.jsonl ]] && exit 0
REC_OUT=$out $P debug/design_039/record_figure.py $sd $w > $log 2>&1
grep "^{" $log | sed "s/^/$v /"; grep -q Traceback $log && echo "$v $w $sd FAILED (see $log)"

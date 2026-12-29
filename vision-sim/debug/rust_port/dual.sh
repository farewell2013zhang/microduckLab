#!/bin/zsh
# dual.sh kind world seed : one netBb18 run with the Rust tracker checked alongside; outputs in the scratch dir given by DUAL_OUT
P=~/MicroduckLab/.venvs/vision-sim/bin/python
cd ~/MicroduckLab/vision-sim
export STILL_PX=1 TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2,pieces2,layers,precise,regionpaths,detectalways,waitbest,lightodds,still1px,trailedge,fastest
export LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2 NET_BGIN=1 NET_SWMOV=1 NET_COAST=1 NET_SEETHRU=2
mkdir -p $DUAL_OUT/rec
export REC_OUT=$DUAL_OUT/rec DUAL_LOG=$DUAL_OUT/dual_$2_s$3.jsonl
$P debug/rust_port/dual_run.py $1 $2:$3 > $DUAL_OUT/dual_$2_s$3.log 2>&1
grep "^{" $DUAL_OUT/dual_$2_s$3.log | tail -1
rm -f $DUAL_OUT/rec/$2_s$3.npz

#!/bin/zsh
# one recorded run: run_job.sh TAG kind world seed   (env for the variant comes from the caller: OUTP, extra exports)
# TAG names the output folders data/<TAG>_{seq,held,real}; full output kept in jobs/logs/
P=~/MicroduckLab/.venvs/vision-sim/bin/python
cd ~/MicroduckLab/vision-sim
J=debug/design_042/jobs
export STILL_PX=1 TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2,pieces2,layers,precise,regionpaths,detectalways,waitbest,lightodds,still1px,trailedge,fastest
tag=$1; kind=$2; w=$3; sd=$4; out=data/${tag}_$kind; log=$J/logs/${tag}_${kind}_${w}_s${sd}.log
[[ -f $out/${w}_s${sd}.jsonl ]] && exit 0
if [[ $kind == real ]]; then
  REC_OUT=$out $P realistic_worlds.py record $w:$sd > $log 2>&1
else
  REC_OUT=$out $P debug/design_029/record_runs.py $w:$sd > $log 2>&1
fi
grep "^{" $log | sed "s/^/$tag $kind /"; grep -q Traceback $log && echo "$tag $kind $w $sd FAILED (see $log)"

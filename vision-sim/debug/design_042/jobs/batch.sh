#!/bin/zsh
# batch.sh TAG [env assignments...]: the 40 evaluation runs, 2 at a time (user: at most 2 in parallel)
cd ~/MicroduckLab/vision-sim
J=debug/design_042/jobs
tag=$1; shift
for kv in "$@"; do export $kv; done
sed "s/^/$tag /" $J/runs40.txt | xargs -P ${BATCH_P:-2} -L 1 $J/run_job.sh > $J/logs/batch_$tag.log 2>&1
echo ALL_DONE >> $J/logs/batch_$tag.log

#!/bin/zsh
# t5b/queue.sh: wait until no T5b run script and no twin binary runs, then run t5b/batch.sh with $RUNS (one batch)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
while pgrep -f "run_t5[b]?.sh [0-9]" >/dev/null || pgrep -f "^[^ ]*/target_t[0-9a-z]*/release/vnav-twin" >/dev/null; do sleep 15; done
exec ./t5b/batch.sh

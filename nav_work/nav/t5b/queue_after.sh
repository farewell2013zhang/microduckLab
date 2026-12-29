#!/bin/zsh
# t5b/queue_after.sh LOG: wait until LOG says BATCH DONE, then t5b/queue.sh (one batch at a time)
until grep -q "BATCH DONE" $1 2>/dev/null; do sleep 30; done
exec /Users/samsung-pc/MicroduckLab/nav_work/nav/t5b/queue.sh

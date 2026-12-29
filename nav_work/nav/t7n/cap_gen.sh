#!/bin/zsh
# t7n/cap_gen.sh: stop the datagen batches a (3000-) and b (3080-) after 30 scenes each; then c for 3170-3189 (memory rule: at most 2 runs in parallel) (time budget); c (3160-3199) runs to its end.
D=/Users/samsung-pc/MicroduckLab/vision-sim/data/datagen_gen
da=0; db=0
while [ $da = 0 -o $db = 0 ]; do
  if [ $da = 0 -a -f $D/s3029_preview.png ]; then pkill -f "datagen.py data/datagen_gen 3000 " ; da=1; echo "stopped a $(date)"; fi
  if [ $db = 0 -a -f $D/s3109_preview.png ]; then pkill -f "datagen.py data/datagen_gen 3080 " ; db=1; echo "stopped b $(date)"; fi
  sleep 20
done
cd /Users/samsung-pc/MicroduckLab/vision-sim && /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python datagen.py data/datagen_gen $(seq -s ' ' 3170 3189) > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7n/gen_c2.log 2>&1
echo "c2 done $(date)"

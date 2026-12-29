#!/bin/zsh
# t13c/conv_all13c.sh: slice each T13c recording once its truth exists: 1010-1023 -> data/twin_t13c (training), 1024/1025 ->
# data/twin_t13c_val (validation only). Raw JPEGs of training seeds deleted after slicing (val seeds kept for bias calibration).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13c
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for s in $(seq 1010 1025); do
  until grep -q "frames" runs/truth_t13c_l_s$s.log 2>/dev/null; do grep -q "BATCH DONE" batch.log && [ ! -f runs/truth_t13c_l_s$s.log ] && break; sleep 30; done
  [ -f runs/truth_t13c_l_s$s.log ] || { echo "s$s no truth"; continue; }
  if [ $s -ge 1024 ]; then CONV_OUT=/Users/samsung-pc/MicroduckLab/vision-sim/data/twin_t13c_val $PY conv_13c.py t13c_l_s$s 2>&1 | tail -1
  else $PY conv_13c.py t13c_l_s$s 2>&1 | tail -1 && rm -rf runs/t13c_l_s${s}_frames; fi
done
echo CONV DONE

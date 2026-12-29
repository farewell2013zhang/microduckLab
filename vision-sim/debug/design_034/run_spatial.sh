#!/bin/zsh
# 034c: fit the spatial coupling on seed 300, score seed 300, copy the tables, score seed 302 (held out)
P=~/MicroduckLab/.venvs/vision-sim/bin/python
cd ~/MicroduckLab/vision-sim
$P -u debug/design_034/smooth.py --calib-spatial 2>&1 | grep -v Warn | grep -v ": done" | tee debug/design_034/smooth_spatial_calib.txt
$P -u debug/design_034/smooth.py --spatial 2>&1 | grep -v Warn | tee debug/design_034/smooth_spatial_seed300.txt
cp debug/design_034/smooth.py debug/design_034/smooth_tables.json ~/MicroduckLab/vision-sim-val/debug/design_034/
cd ~/MicroduckLab/vision-sim-val
$P -u debug/design_034/smooth.py --spatial 2>&1 | grep -v Warn | tee debug/design_034/smooth_spatial_seed302.txt

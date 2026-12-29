#!/bin/zsh
P=~/MicroduckLab/.venvs/vision-sim/bin/python
cd ~/MicroduckLab/vision-sim-val
$P -u debug/design_034/smooth.py --spatial wood_fast pulsing_light_wood walker_on_wood 2>&1 | grep -v Warn | tee debug/design_034/smooth_spatial2_seed302_first3.txt
cd ~/MicroduckLab/vision-sim
$P -u debug/design_034/smooth.py --spatial 2>&1 | grep -v Warn | tee debug/design_034/smooth_spatial2_seed300.txt
cd ~/MicroduckLab/vision-sim-val
$P -u debug/design_034/smooth.py --spatial carpet_rolling pulsing_light_circle stop_and_go wood_circle tile_approach plain_crossing tile_fast 2>&1 | grep -v Warn | tee debug/design_034/smooth_spatial2_seed302_rest.txt

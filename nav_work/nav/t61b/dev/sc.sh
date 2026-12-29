#!/bin/zsh
# dev/sc.sh PFDIR SET VARIANT_EXTRAS TAG...: combo + dsc61b of a post-filtered ALL dir (twin/sim) -> PFDIR/C12_EX.json + summary line
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t61b; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
pf=$1; st=$2; ex=$3; shift 3
$PY ../t61/combo61.py self $pf "$ex" $pf/C12_$ex > /dev/null
$PY dsc61b.py t59 ../t59/out/sets/$st/NEW $pf/C12_$ex $@ > $pf/C12_$ex.json
$PY -c "
import json,sys; d=json.load(open('$pf/C12_$ex.json')); c=d['newc']; print('$ex', {k:c[k] for k in ('false','false2','spill_major','spill_minor','spill2','refl','hit','mov','seg_found','seg','iou','s4g')})"

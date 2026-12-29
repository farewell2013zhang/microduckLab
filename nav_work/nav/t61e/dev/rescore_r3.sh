#!/bin/zsh
# re-score the T61d dev r3 outputs (t61d/out/dev/r3, untouched) with the t61e scorers -> res/dev_t61d_r3_rescored.txt
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61e; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
O=$N/t61d/out/dev/r3; P=out/dev/r3re; mkdir -p $P; PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233); : > res/dev_t61d_r3_rescored.txt
for ex in S3 S4 S3+S4; do mm=main1
  $PY dsc61e.py t59 $N/t59/out/sets/fresh59/NEW $O/tw/$mm/C12_$ex t59a_l_s280 t59b_l_s281 > $P/tw_C12_$ex.json 2>/dev/null
  $PY dsc61e.py twin $T61/out/ref/probe58 $O/dP/$mm/C12_$ex $PT > $P/dP_C12_$ex.json 2>/dev/null
  TD=$N/t60 OUTD=$O/dY/$mm/C12_$ex $PY score61e.py devY devr3re_C12_$ex y60c_l_s603 y60f_l_s606 > /dev/null 2>&1
  for s in tw dP; do $PY -c "
import json; d=json.load(open('$P/${s}_C12_$ex.json')); c=d['newc']; r=d['refc']
print('$s C12_$ex', {k:c[k] for k in ('false','false2','spill_major','spill_minor','refl','osh','mir','hit','seg_found','seg')}, 'REF', {k:r[k] for k in ('false','spill_major','osh','mir','seg_found')})" >> res/dev_t61d_r3_rescored.txt; done
  $PY -c "
import json; d=json.load(open('res/sets/score61_devY_devr3re_C12_$ex.json')); print('dY C12_$ex', {k:d[k] for k in ('false_frames','false2','spill_major','osh_frames','seg_found','seg','visits_found','visits')})" >> res/dev_t61d_r3_rescored.txt
done

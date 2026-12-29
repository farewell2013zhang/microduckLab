#!/bin/zsh
# t61e dev/devrun.sh RUN: pf61d on dev sets (twin s280+s281, probe dP, old yard dY) into out/dev/RUN/main1, combos C12_S3 / S4 / S3+S4,
# scores (dsc61d / score61d) -> res/dev_RUN.txt. env passes through (PF, SBNB, ...). Marker logs/DEV_RUN.DONE
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61e; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=$1; O=out/dev/$R; mkdir -p $O; rm -f logs/DEV_$R.DONE
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233)
( OUT=$O/tw $PY pf61e.py fresh59 t59a_l_s280 > logs/dev_${R}_a.log 2>&1; OUT=$O/dP $PY pf61e.py dP $PT > logs/dev_${R}_dP.log 2>&1 ) &
( OUT=$O/tw $PY pf61e.py fresh59 t59b_l_s281 > logs/dev_${R}_b.log 2>&1; for t in y60c_l_s603 y60f_l_s606; do OUT=$O/dY $PY pf61e.py dY $t >> logs/dev_${R}_dY.log 2>&1; done ) &
wait
: > res/dev_$R.txt
for ex in S3 S4 S3+S4; do mm=main1
  $PY $T61/combo61.py self $O/tw/$mm "$ex" $O/tw/$mm/C12_$ex > /dev/null
  LIST=$O/list_tw_C12_$ex.txt $PY dsc61e.py t59 $N/t59/out/sets/fresh59/NEW $O/tw/$mm/C12_$ex t59a_l_s280 t59b_l_s281 > $O/tw_${mm}_C12_$ex.json 2>/dev/null
  $PY $T61/combo61.py self $O/dP/$mm "$ex" $O/dP/$mm/C12_$ex > /dev/null
  LIST=$O/list_dP_C12_$ex.txt $PY dsc61e.py twin $T61/out/ref/probe58 $O/dP/$mm/C12_$ex $PT > $O/dP_${mm}_C12_$ex.json 2>/dev/null
  $PY $T61/combo61.py self $O/dY/$mm "$ex" $O/dY/$mm/C12_$ex > /dev/null
  TD=$N/t60 OUTD=$O/dY/$mm/C12_$ex $PY score61e.py devY dev${R}_C12_$ex y60c_l_s603 y60f_l_s606 > /dev/null 2>&1
  for s in tw dP; do $PY -c "
import json; d=json.load(open('$O/${s}_${mm}_C12_$ex.json')); c=d['newc']; r=d['refc']
print('$s C12_$ex', {k:c[k] for k in ('false','false2','spill_major','spill_minor','refl','osh','mir','hit','seg_found','seg')}, 'REF', {k:r[k] for k in ('false','spill_major','osh','seg_found')})" >> res/dev_$R.txt; done
  $PY -c "
import json; d=json.load(open('res/sets/score61_devY_dev${R}_C12_$ex.json')); print('dY C12_$ex', {k:d[k] for k in ('false_frames','false2','spill_major','osh_frames','seg_found','seg','visits_found','visits')})" >> res/dev_$R.txt
done
cat $O/tw/time_*.txt $O/dP/time_*.txt $O/dY/time_*.txt | awk '{t+=$1; n+=$5} END {printf "pf61d dev %.0f s over %d frames = %.2f ms/frame\n", t, n, 1000*t/n}' >> res/dev_$R.txt
echo DONE > logs/DEV_$R.DONE

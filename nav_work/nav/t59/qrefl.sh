N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t59; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
TW=(t59a_l_s280 t59b_l_s281 t59c_l_s282 t59d_l_s283); typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " logs/simlist.txt | cut -d' ' -f3-)"; done
for d in T47 NEW; do nice -n 10 $PY refl59.py fresh59 fresh59 $d $TW || { echo FAIL > logs/REFL.FAIL; exit 1; }; done
for dom in seq held real photo_old photo_gen; do T=(${=DOMT[$dom]}); for d in T47 NEW; do nice -n 10 $PY refl59.py sim_$dom sim $d $T || { echo FAIL > logs/REFL.FAIL; exit 1; }; done; done
echo DONE > logs/REFL.DONE

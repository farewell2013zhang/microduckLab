#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t61; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P="t42v_l_s217:126,t42v_l_s217:3870,t42v_l_s217:7405,t42v_l_s217:8641,t42v_l_s218:2506,t42v_l_s233:2144,t42v_l_s233:2464,t42v_l_s233:7158,t42v_l_s233:7319,t42v_l_s233:9553,t42v_l_s233:10302"
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233)
while [ ! -f logs/QD4.DONE ]; do sleep 30; done
C=NEW+S1+S2+S3+S4+OVX=0
rm -rf out/sets/dP5 out/sets/dY5
( CHUNKS=$P nice -n 5 $PY evalrun61.py $C 0 1 dP5 twin $PT > logs/dP5.log 2>&1 ) &
( for t in y60c_l_s603 y60f_l_s606; do nice -n 5 $PY evalrun61.py $C 0 1 dY5 t60 $t > logs/dY5_$t.log 2>&1; done ) &
wait
for ex in "" S3 S4 S3+S4; do
  $PY combo61.py self out/sets/dP5/$C "$ex" out/sets/dP5/C12${ex:+_$ex}; $PY combo61.py self out/sets/dY5/$C "$ex" out/sets/dY5/C12${ex:+_$ex}
  echo "C12${ex:+_$ex} $($PY dsc61.py twin out/ref/probe58 out/sets/dP5/C12${ex:+_$ex} $PT)" >> res/dev_dP5.txt
  TD=../t60 CDIR=dY5 DRAW=1 $PY score61.py dY5 C12${ex:+_$ex} y60c_l_s603 y60f_l_s606 > logs/score_dY5_C12${ex:+_$ex}.log 2>&1
done
echo DONE > logs/QD5.DONE

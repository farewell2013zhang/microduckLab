#!/bin/zsh
# t61b/qdev.sh: dev ALL runs (identical config to the T61 final ALL run) on the t58 probe chunks (dP) and old yard y60c + y60f (dY), then
# combos C12 / C12_S3 / C12_S4 / C12_S3+S4 and T61 scores. Markers logs/QDEV.DONE | QDEV.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t61b; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=../t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QDEV.DONE logs/QDEV.FAIL
trap '[ -f logs/QDEV.DONE ] || echo "FAIL $(date)" > logs/QDEV.FAIL' EXIT
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && exit 1
P="t42v_l_s217:126,t42v_l_s217:3870,t42v_l_s217:7405,t42v_l_s217:8641,t42v_l_s218:2506,t42v_l_s233:2144,t42v_l_s233:2464,t42v_l_s233:7158,t42v_l_s233:7319,t42v_l_s233:9553,t42v_l_s233:10302"
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233)
C=NEW+S1+S2+S3+S4+OVX=0
# one slot only (the other slot is used for development)
CHUNKS=$P nice -n 5 $PY evalrun61b.py $C 0 1 dP twin $PT > logs/dP.log 2>&1
for t in y60c_l_s603 y60f_l_s606; do nice -n 5 $PY evalrun61b.py $C 0 1 dY t60 $t > logs/dY_$t.log 2>&1; done
ls out/sets/dP/$C/*.fail out/sets/dY/$C/*.fail 2>/dev/null && exit 1
for ex in "" S3 S4 S3+S4; do
  $PY $T61/combo61.py self out/sets/dP/$C "$ex" out/sets/dP/C12${ex:+_$ex} || exit 1; $PY $T61/combo61.py self out/sets/dY/$C "$ex" out/sets/dY/C12${ex:+_$ex} || exit 1
  echo "C12${ex:+_$ex} $($PY $T61/dsc61.py twin $T61/out/ref/probe58 out/sets/dP/C12${ex:+_$ex} $PT)" >> res/dev_dP.txt
done
echo "DONE $(date)" > logs/QDEV.DONE

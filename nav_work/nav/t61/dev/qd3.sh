#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t61; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P="t42v_l_s217:126,t42v_l_s217:3870,t42v_l_s217:7405,t42v_l_s217:8641,t42v_l_s218:2506,t42v_l_s233:2144,t42v_l_s233:2464,t42v_l_s233:7158,t42v_l_s233:7319,t42v_l_s233:9553,t42v_l_s233:10302"
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233)
while [ ! -f logs/QD2.DONE ]; do sleep 30; done
for cfg in NEW+SB+S2 NEW+SB+S1+S2; do
  ( CHUNKS=$P nice -n 5 $PY evalrun61.py $cfg 0 1 dP twin $PT > logs/dP_$cfg.log 2>&1; echo "$cfg $($PY dsc61.py twin out/ref/probe58 out/sets/dP/$cfg $PT)" >> res/dev_dP.txt ) &
done
wait; echo DONE > logs/QD3.DONE

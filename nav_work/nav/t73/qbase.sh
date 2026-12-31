#!/bin/zsh
# T73 base: hold72 MSPL=0 (T72 with MRG split off) on t72/out/det72 (finals + dP s233 chunk) -> out/final_T72ns; dev: oos72 on the t62 dev base
# -> out/dev/det, hold72 MSPL=0 and MSPL=1 (T72 dev reference) -> out/dev/ns, out/dev/t72.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t73; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qbase.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QB.DONE logs/QB.FAIL
fail() { echo "FAIL $* $(date)" > logs/QB.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $(date)" >> $L; df -h / | tail -1 >> $L
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t72/out/det72; F=out/final_T72ns; rm -rf $F; mkdir -p $F
export HP="$V72,MSPL=0"
( IN=$I/fresh59/main1/C12_S3+S4 OUT=$F/fresh59 HLOG=$F/hold_fresh59.jsonl $PY $N/t72/hold72.py fresh59 $TW > logs/h_ns_fresh59.log 2>&1 &&
  IN=$I/sim/main1/C12_S3+S4 OUT=$F/sim HLOG=$F/hold_sim1.jsonl $PY $N/t72/hold72.py sim $H1 > logs/h_ns_sim1.log 2>&1 &&
  IN=$I/dP/main1/C12_S3+S4 OUT=$F/dP HLOG=$F/hold_dP.jsonl $PY $N/t72/hold72.py dP t42v_l_s233 > logs/h_ns_dP.log 2>&1 ) & a=$!
( IN=$I/sim/main1/C12_S3+S4 OUT=$F/sim HLOG=$F/hold_sim2.jsonl $PY $N/t72/hold72.py sim $H2 > logs/h_ns_sim2.log 2>&1 &&
  IN=$I/yard61/main1/C12_S3+S4 OUT=$F/yard61 HLOG=$F/hold_yard61.jsonl $PY $N/t72/hold72.py yard61 $Y > logs/h_ns_yard61.log 2>&1 ) & b=$!
wait $a || fail holdA; wait $b || fail holdB
echo "final ns done $(date)" >> $L
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; X=out/dev/det; rm -rf $X; mkdir -p $X
( IN=$B/tw/main1/C12_S3+S4 OUT=$X/tw LOG72=$X/oos_tw.jsonl $PY $N/t72/oos72.py fresh59 t59a_l_s280 t59b_l_s281 >> $L 2>>logs/oos.err &&
  IN=$B/dP/main1/C12_S3+S4 OUT=$X/dP LOG72=$X/oos_dP.jsonl $PY $N/t72/oos72.py dP t42v_l_s217 t42v_l_s233 >> $L 2>>logs/oos.err ) & a=$!
( IN=$B/dY/main1/C12_S3+S4 OUT=$X/dY LOG72=$X/oos_dY.jsonl $PY $N/t72/oos72.py dY y60c_l_s603 y60f_l_s606 >> $L 2>>logs/oos.err &&
  IN=$SM OUT=$X/simdev LOG72=$X/oos_simdev.jsonl $PY $N/t72/oos72.py sim vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 >> $L 2>>logs/oos.err ) & b=$!
wait $a || fail oosA; wait $b || fail oosB
SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
for V in ns t72; do O=out/dev/$V; rm -rf $O; mkdir -p $O; [ $V = ns ] && export HP="$V72,MSPL=0" || export HP="$V72"
( IN=$X/tw OUT=$O/tw HLOG=$O/hold_tw.jsonl $PY $N/t72/hold72.py fresh59 t59a_l_s280 t59b_l_s281 > logs/h_d${V}_tw.log 2>&1 &&
  IN=$X/dP OUT=$O/dP HLOG=$O/hold_dP.jsonl $PY $N/t72/hold72.py dP t42v_l_s217 t42v_l_s233 > logs/h_d${V}_dP.log 2>&1 ) & a=$!
( IN=$X/dY OUT=$O/dY HLOG=$O/hold_dY.jsonl $PY $N/t72/hold72.py dY y60c_l_s603 y60f_l_s606 > logs/h_d${V}_dY.log 2>&1 &&
  IN=$X/simdev OUT=$O/simdev HLOG=$O/hold_simdev.jsonl $PY $N/t72/hold72.py sim $SD > logs/h_d${V}_simdev.log 2>&1 ) & b=$!
wait $a || fail devhold$V; wait $b || fail devhold$V; done
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/QB.DONE; echo "DONE $(date)" >> $L

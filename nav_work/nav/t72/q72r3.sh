#!/bin/zsh
# dev r1: oos72 (A2 RS + SLC 1.5 + MVS, GB on) on the t62 dev base, then hold72 STA=1,VEB=1 with MRG split on (r1) / off (r1b)
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qr3.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QR3.DONE logs/QR3.FAIL
fail() { echo "FAIL $* $(date)" > logs/QR3.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $(date)" >> $L; df -h / | tail -1 >> $L
V70="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; X=out/dev/det_r1; rm -rf $X out/dev/det_r1b; mkdir -p $X
( IN=$B/tw/main1/C12_S3+S4 OUT=$X/tw LOG72=$X/oos_tw.jsonl $PY oos72.py fresh59 t59a_l_s280 t59b_l_s281 >> $L 2>>logs/oos.err &&
  IN=$B/dP/main1/C12_S3+S4 OUT=$X/dP LOG72=$X/oos_dP.jsonl $PY oos72.py dP t42v_l_s217 t42v_l_s233 >> $L 2>>logs/oos.err ) & a=$!
( IN=$B/dY/main1/C12_S3+S4 OUT=$X/dY LOG72=$X/oos_dY.jsonl $PY oos72.py dY y60c_l_s603 y60f_l_s606 >> $L 2>>logs/oos.err &&
  IN=$SM OUT=$X/simdev LOG72=$X/oos_simdev.jsonl $PY oos72.py sim vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 >> $L 2>>logs/oos.err ) & b=$!
wait $a || fail oosA; wait $b || fail oosB
ln -s det_r1 out/dev/det_r1b
./q72d.sh r1 "$V70,STA=1,VEB=1" || fail r1
./q72d.sh r1b "$V70,STA=1,VEB=1,MSPL=0" || fail r1b
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/QR3.DONE

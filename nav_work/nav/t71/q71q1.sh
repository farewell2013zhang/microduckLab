#!/bin/zsh
# t71/q71q1.sh: T71 queue 1, no decisions inside. (0) wait for q71m (T70 MRG event log, identity check); (1) oos71 on the dev detector outputs
# + dev r1 (q71d.sh, T70 hold flags); (2) oos71 on the final detector outputs + final T71 (q71f.sh); (3) false_all T71 (dsc70 / score70 ALLF)
# + falseall71 T70 T71. Markers logs/Q1.DONE | logs/Q1.FAIL; log logs/q1.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t71; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q1.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q1.DONE logs/Q1.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q1.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
until [ -f logs/Q71M.DONE ] || [ -f logs/Q71M.FAIL ]; do sleep 30; done
cat logs/q71m.log >> $L
V70="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; X=out/dev/det_r1; rm -rf $X; mkdir -p $X
( IN=$B/tw/main1/C12_S3+S4 OUT=$X/tw LOG71=$X/oos_tw.jsonl $PY oos71.py fresh59 t59a_l_s280 t59b_l_s281 >> $L 2>logs/oos.err &&
  IN=$B/dP/main1/C12_S3+S4 OUT=$X/dP LOG71=$X/oos_dP.jsonl $PY oos71.py dP t42v_l_s217 t42v_l_s233 >> $L 2>>logs/oos.err ) & a=$!
( IN=$B/dY/main1/C12_S3+S4 OUT=$X/dY LOG71=$X/oos_dY.jsonl $PY oos71.py dY y60c_l_s603 y60f_l_s606 >> $L 2>>logs/oos.err &&
  IN=$SM OUT=$X/simdev LOG71=$X/oos_simdev.jsonl $PY oos71.py sim vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 >> $L 2>>logs/oos.err ) & b=$!
wait $a || fail oosdevA; wait $b || fail oosdevB
./q71d.sh r1 "$V70" || fail r1; chk
TW=(t59c_l_s282 t59d_l_s283); SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
I=$N/t61e/out/final; X=out/det71; rm -rf $X
for s in fresh59 sim dP yard61; do mkdir -p $X/$s/main1; done
H1=(${SIM[1,32]}); H2=(${SIM[33,-1]})
( IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/fresh59/main1/C12_S3+S4 LOG71=$X/oos_fresh59.jsonl $PY oos71.py fresh59 $TW >> $L 2>>logs/oos.err &&
  IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG71=$X/oos_sim1.jsonl $PY oos71.py sim $H1 >> $L 2>>logs/oos.err &&
  IN=$I/dP/main1/C12_S3+S4 OUT=$X/dP/main1/C12_S3+S4 LOG71=$X/oos_dP.jsonl $PY oos71.py dP t42v_l_s233 >> $L 2>>logs/oos.err ) & a=$!
( IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG71=$X/oos_sim2.jsonl $PY oos71.py sim $H2 >> $L 2>>logs/oos.err &&
  IN=$I/yard61/main1/C12_S3+S4 OUT=$X/yard61/main1/C12_S3+S4 LOG71=$X/oos_yard61.jsonl $PY oos71.py yard61 $Y >> $L 2>>logs/oos.err ) & b=$!
wait $a || fail oosfA; wait $b || fail oosfB
echo "oos final done $(date)" >> $L; chk
./q71f.sh "$V70" T71 || fail final; chk
REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
VN=T71; F=out/final_$VN; DX=draw/false_all_T71
ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || fail fa1
for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || fail fa2; done
ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY $N/t70/score70.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || fail fa3
$PY falseall71.py T70 T71 >> $L 2>&1 || echo "falseall failed" >> $L
$PY $N/t69/birdhit69.py $N/t70/res/sets/score61_yard61_T70_C12_S3+S4.json res/sets/score61_yard61_T71_C12_S3+S4.json > res/bird_final.txt 2>&1
echo "DONE $(date)" > logs/Q1.DONE; echo "DONE $(date)" >> $L

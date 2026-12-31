#!/bin/zsh
# t75/qdev75.sh R "PP": dev round R: prop75 -> oos72 -> dedupe -> hold72 (T72 flags) on the t62 dev base (tw, dP, dY) + sim dev -> out/dev/b_R;
# dev scoring q75dsc.sh -> res/dev_b_R.txt. T72 dev numbers: res/dev_t72.txt (copied from t74, same inputs). Markers logs/QD_R.DONE / QD_R.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t75; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; R=$1; L=logs/qd_$R.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QD_$R.DONE logs/QD_$R.FAIL
fail() { echo "FAIL $* $(date)" > logs/QD_$R.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date) PP=$2" >> $L; chk
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4
SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A ST TG IB; ST=(tw fresh59 dP dP dY dY simdev sim); TG=(tw "t59a_l_s280 t59b_l_s281" dP "t42v_l_s217 t42v_l_s233" dY "y60c_l_s603 y60f_l_s606" simdev "$SD")
IB=(tw $B/tw/main1/C12_S3+S4 dP $B/dP/main1/C12_S3+S4 dY $B/dY/main1/C12_S3+S4 simdev $SM)
export PP=$2; P=out/dev/p_$R; Bo=out/dev/b_$R; rm -rf $P $Bo; mkdir -p $P $Bo
prop() { IN=${IB[$1]} OUT=$P/d0/$1 PLOG=$P/prop_$1.jsonl CANDLOG=$P/cand_$1.jsonl $PY prop75.py ${ST[$1]} ${=TG[$1]} >> $L 2>&1 &&
         IN=$P/d0/$1 OUT=$P/d1/$1 LOG72=$P/oos_$1.jsonl $PY $N/t72/oos72.py ${ST[$1]} ${=TG[$1]} >> $L 2>>logs/oos.err &&
         MODE=dedupe IN=$P/d1/$1 OUT=$P/d2/$1 $PY prop75.py ${ST[$1]} ${=TG[$1]} >> $L 2>&1 &&
         HP=$V72 IN=$P/d2/$1 OUT=$Bo/$1 HLOG=$Bo/hold_$1.jsonl $PY $N/t72/hold72.py ${ST[$1]} ${=TG[$1]} > logs/h_b${R}_$1.log 2>&1; }
( prop tw && prop simdev ) & a=$!; ( prop dP && prop dY ) & b=$!; wait $a || fail propA; wait $b || fail propB
echo "prop done $(date)" >> $L; chk
./q75dsc.sh b_$R $Bo || fail dsc
cat $P/d0/*/time75_*.txt | awk '{t+=$1;n+=$2} END {printf "prop75 %.1f s over %d frames = %.1f ms/frame\n", t, n, 1000*t/n}' > res/devtime_$R.txt
cat $P/prop_*.jsonl | grep '"rej"' > res/devrej_$R.txt
rm -rf $P/d1 $P/d2; chk; echo "DONE $(date)" > logs/QD_$R.DONE; echo "DONE $(date)" >> $L

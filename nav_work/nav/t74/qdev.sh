#!/bin/zsh
# t74/qdev.sh R "PP" "RP": dev round R. (0, once) T72 dev = oos72 + hold72 on the t62 dev base -> out/dev/t72 (+ det);
# T74a = rco74 on out/dev/t72 -> out/dev/a_R; T74b = prop74 -> oos72 -> dedupe -> hold72 -> out/dev/b_R; T74 = rco74 on b_R -> out/dev/ab_R;
# dev scoring (q74dsc.sh) of t72, a_R, b_R, ab_R. Markers logs/QD_R.DONE / QD_R.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t74; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; R=$1; L=logs/qd_$R.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QD_$R.DONE logs/QD_$R.FAIL
fail() { echo "FAIL $* $(date)" > logs/QD_$R.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date) PP=$2 RP=$3" >> $L; chk
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4
SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A ST TG IB; ST=(tw fresh59 dP dP dY dY simdev sim); TG=(tw "t59a_l_s280 t59b_l_s281" dP "t42v_l_s217 t42v_l_s233" dY "y60c_l_s603 y60f_l_s606" simdev "$SD")
IB=(tw $B/tw/main1/C12_S3+S4 dP $B/dP/main1/C12_S3+S4 dY $B/dY/main1/C12_S3+S4 simdev $SM)
# run CMD over the 4 dev sets, 2 in parallel: pair (tw, dP) and (dY, simdev); CMD gets set name
par() { ( $1 tw && $1 dP ) & local a=$!; ( $1 dY && $1 simdev ) & local b=$!; wait $a || return 1; wait $b || return 1; }
if [ ! -e out/dev/t72/DONE ]; then
  oosb() { IN=${IB[$1]} OUT=out/dev/det/$1 LOG72=out/dev/det/oos_$1.jsonl $PY $N/t72/oos72.py ${ST[$1]} ${=TG[$1]} >> $L 2>>logs/oos.err; }
  holdb() { HP=$V72 IN=out/dev/det/$1 OUT=out/dev/t72/$1 HLOG=out/dev/t72/hold_$1.jsonl $PY $N/t72/hold72.py ${ST[$1]} ${=TG[$1]} > logs/h_t72_$1.log 2>&1; }
  rm -rf out/dev/det out/dev/t72; mkdir -p out/dev/det out/dev/t72
  par oosb || fail oosT72; par holdb || fail holdT72; touch out/dev/t72/DONE
  ./q74dsc.sh t72 out/dev/t72 || fail dsct72
fi
echo "t72 ready $(date)" >> $L; chk
export PP=$2 RP=$3; A=out/dev/a_$R; P=out/dev/p_$R; Bo=out/dev/b_$R; AB=out/dev/ab_$R; rm -rf $A $P $Bo $AB; mkdir -p $A $P $Bo $AB
rcoa() { IN=out/dev/t72/$1 OUT=$A/$1 RLOG=$A/r_$1.jsonl $PY rco74.py ${ST[$1]} ${=TG[$1]} >> $L 2>&1; }
prop() { IN=${IB[$1]} OUT=$P/d0/$1 PLOG=$P/prop_$1.jsonl $PY prop74.py ${ST[$1]} ${=TG[$1]} >> $L 2>&1 &&
         IN=$P/d0/$1 OUT=$P/d1/$1 LOG72=$P/oos_$1.jsonl $PY $N/t72/oos72.py ${ST[$1]} ${=TG[$1]} >> $L 2>>logs/oos.err &&
         MODE=dedupe IN=$P/d1/$1 OUT=$P/d2/$1 $PY prop74.py ${ST[$1]} ${=TG[$1]} >> $L 2>&1 &&
         HP=$V72 IN=$P/d2/$1 OUT=$Bo/$1 HLOG=$Bo/hold_$1.jsonl $PY $N/t72/hold72.py ${ST[$1]} ${=TG[$1]} > logs/h_b${R}_$1.log 2>&1; }
rcoab() { IN=$Bo/$1 OUT=$AB/$1 RLOG=$AB/r_$1.jsonl $PY rco74.py ${ST[$1]} ${=TG[$1]} >> $L 2>&1 && cp $Bo/hold_$1.jsonl $AB/; }
par prop || fail prop; echo "prop done $(date)" >> $L; chk
par rcoa || fail rcoa; for s in tw dP dY simdev; do cp out/dev/t72/hold_$s.jsonl $A/; done
par rcoab || fail rcoab; echo "rco done $(date)" >> $L
( ./q74dsc.sh a_$R $A ) & a=$!; ( ./q74dsc.sh b_$R $Bo ) & b=$!; wait $a || fail dsca; wait $b || fail dscb
./q74dsc.sh ab_$R $AB || fail dscab
cat $P/d0/*/time74_*.txt | awk '{t+=$1;n+=$2} END {printf "prop74 %.1f s over %d frames = %.1f ms/frame\n", t, n, 1000*t/n}' > res/devtime_$R.txt
chk; echo "DONE $(date)" > logs/QD_$R.DONE; echo "DONE $(date)" >> $L

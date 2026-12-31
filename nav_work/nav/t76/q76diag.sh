#!/bin/zsh
# t76/q76diag.sh: outline-change audit (user rule 2026-12-31) of the hold's moving() test, T76 and T72. Markers logs/Q76D.DONE / FAIL.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t76; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q76diag.log
rm -f logs/Q76D.DONE logs/Q76D.FAIL; fail() { echo "FAIL $* $(date)" > logs/Q76D.FAIL; exit 1; }
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"; H76="$V72,PRA=0"; export PP=""
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); D=out/diag; mkdir -p $D
echo "start $(date)" >> $L; df -h / | tail -1 >> $L
t76() { local sub=$1 st=$2; shift 2; mkdir -p $D/d1/$st $D/d2/$st
  IN=out/pf/d0/$st OUT=$D/d1/$st LOG72=$D/oos_$sub.jsonl $PY $N/t72/oos72.py $st $@ >> $L 2>>$L &&
  MODE=dedupe IN=$D/d1/$st OUT=$D/d2/$st $PY prop76.py $st $@ >> $L 2>&1 &&
  HP=$H76 IN=$D/d2/$st OUT=$D/h76/$st HLOG=$D/hold76_$sub.jsonl DIAGLOG=$D/diag_T76_$sub.jsonl $PY diag76.py $st $@ >> $L 2>&1; }
t72() { local sub=$1 st=$2; shift 2
  HP=$V72 IN=$N/t72/out/det72/$st/main1/C12_S3+S4 OUT=$D/h72/$st HLOG=$D/hold72_$sub.jsonl DIAGLOG=$D/diag_T72_$sub.jsonl $PY diag76.py $st $@ >> $L 2>&1; }
( t76 fresh59 fresh59 $TW && t76 sim1 sim $H1 && t76 dP dP t42v_l_s233 && t76 sim2 sim $H2 && t76 yard61 yard61 $Y ) & a=$!
( t72 fresh59 fresh59 $TW && t72 sim1 sim $H1 && t72 dP dP t42v_l_s233 && t72 sim2 sim $H2 && t72 yard61 yard61 $Y ) & b=$!
wait $a || fail t76; wait $b || fail t72
for v in 76 72; do echo "holdlog lines diag T$v $(cat $D/hold${v}_*.jsonl | wc -l)" >> $L; done
echo "holdlog lines final T76 $(cat out/final_T76/hold_*.jsonl | wc -l) T72 $(cat $N/t72/out/final_T72/hold_*.jsonl | wc -l)" >> $L
df -h / | tail -1 >> $L; echo "DONE $(date)" > logs/Q76D.DONE; echo "DONE $(date)" >> $L

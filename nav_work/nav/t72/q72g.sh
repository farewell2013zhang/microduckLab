#!/bin/zsh
# ablations on the finals: T72g = B off (P72 GBK=0: oos71 ws/wsb drops never refused; VE guard + slip unchanged), T72ns = MRG split off (det72, MSPL=0)
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qg.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QG.DONE logs/QG.FAIL; fail() { echo "FAIL $* $(date)" > logs/QG.FAIL; exit 1; }
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"
REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t61e/out/final
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
X=out/det72g; rm -rf $X out/det72nb out/final_T72nb; for s in fresh59 sim dP yard61; do mkdir -p $X/$s/main1; done
export P72="GBK=0"
( IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/fresh59/main1/C12_S3+S4 LOG72=$X/oos_fresh59.jsonl $PY oos72.py fresh59 $TW >> $L 2>&1 &&
  IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG72=$X/oos_sim1.jsonl $PY oos72.py sim $H1 >> $L 2>&1 &&
  IN=$I/dP/main1/C12_S3+S4 OUT=$X/dP/main1/C12_S3+S4 LOG72=$X/oos_dP.jsonl $PY oos72.py dP t42v_l_s233 >> $L 2>&1 ) & a=$!
( IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG72=$X/oos_sim2.jsonl $PY oos72.py sim $H2 >> $L 2>&1 &&
  IN=$I/yard61/main1/C12_S3+S4 OUT=$X/yard61/main1/C12_S3+S4 LOG72=$X/oos_yard61.jsonl $PY oos72.py yard61 $Y >> $L 2>&1 ) & b=$!
wait $a || fail oA; wait $b || fail oB; unset P72
DETD=det72g ./q72fb.sh "$V72" T72g || fail fbg
DETD=det72 ./q72fb.sh "$V72,MSPL=0" T72ns || fail fbns
fa() { local VN=$1 F=$2 DX=draw/false_all_$1; rm -rf $DX
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY score72b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; }
allf() { local VN=$1 F=$2
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
( fa T72g out/final_T72g && allf T72g out/final_T72g ) & a=$!; ( fa T72ns out/final_T72ns && allf T72ns out/final_T72ns ) & b=$!; wait $a || fail fag; wait $b || fail fans
$PY falseall72.py T71b T72g T72ns T72 >> $L 2>&1 || fail falseall
$PY mktab72.py T71b T72g T72ns T72 > logs/mktab72.log 2>&1 || fail mktab
G=""; for s in fresh59 sim1 sim2 yard61; do st=${s%[12]}; G="$G $st:out/det72/oos_$s.jsonl:$I/$st/main1/C12_S3+S4"; done
$PY gbclass72.py res/gb_keep_final.json draw/gb_keep ${=G} > logs/gbclass.log 2>&1 || echo "gbclass failed" >> $L
echo DONE > logs/QG.DONE

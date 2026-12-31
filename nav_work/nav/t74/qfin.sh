#!/bin/zsh
# t74/qfin.sh "PP" "RP": untuned final. T74b = prop74 -> oos72 -> dedupe -> hold72 (T72 flags) on the t61e finals -> out/final_T74b;
# T74a = rco74 on t72/out/final_T72; T74 = rco74 on out/final_T74b; scoring (q74sc, false_all, ALLF), falseall74, mktab74, bird.
# Marker logs/QF.DONE / QF.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t74; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qf.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QF.DONE logs/QF.FAIL
fail() { echo "FAIL $* $(date)" > logs/QF.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date) PP=$1 RP=$2" >> $L; chk; export PP=$1 RP=$2
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t61e/out/final; T72F=$N/t72/out/final_T72
PF=out/pf; FB=out/final_T74b; FA=out/final_T74a; FAB=out/final_T74
W="vs59rea_bedroom_carpet_walker_s310:50-100;t59d_l_s283:4830-4870;vs59hld_walker_on_tile_s303:93-97;vs59rea_boxes_tile_cardboard_s310:162-166;vs59hld_camo_wood_s304:76-80"
# prop SUB SET TAGS...: prop74 -> oos72 -> dedupe -> hold72
prop() { local sub=$1 st=$2; shift 2; mkdir -p $PF/d0/$st $PF/d1/$st $PF/d2/$st $FB/$st
  WATCH=$W IN=$I/$st/main1/C12_S3+S4 OUT=$PF/d0/$st PLOG=$PF/prop_$sub.jsonl DBG74=$PF/dbg_$sub.pkl $PY prop74.py $st $@ >> $L 2>&1 &&
  IN=$PF/d0/$st OUT=$PF/d1/$st LOG72=$PF/oos_$sub.jsonl $PY $N/t72/oos72.py $st $@ >> $L 2>>logs/oos.err &&
  MODE=dedupe IN=$PF/d1/$st OUT=$PF/d2/$st $PY prop74.py $st $@ >> $L 2>&1 &&
  HP=$V72 IN=$PF/d2/$st OUT=$FB/$st HLOG=$FB/hold_$sub.jsonl $PY $N/t72/hold72.py $st $@ > logs/h_fb_$sub.log 2>&1; }
if [ ! -e $FB/DONE ]; then rm -rf $PF $FB
  ( prop fresh59 fresh59 $TW && prop sim1 sim $H1 && prop dP dP t42v_l_s233 ) & a=$!
  ( prop sim2 sim $H2 && prop yard61 yard61 $Y ) & b=$!
  wait $a || fail propA; wait $b || fail propB; touch $FB/DONE
fi
echo "T74b done $(date)" >> $L; chk
# rco SRC DST SUB SET TAGS...
rco() { local src=$1 dst=$2 sub=$3 st=$4; shift 4; mkdir -p $dst/$st
  WATCH=$W IN=$src/$st OUT=$dst/$st RLOG=$dst/r_$sub.jsonl DBG74R=$dst/dbg_$sub.pkl $PY rco74.py $st $@ >> $L 2>&1; }
rcoall() { rco $1 $2 fresh59 fresh59 $TW && rco $1 $2 sim1 sim $H1 && rco $1 $2 dP dP t42v_l_s233 && rco $1 $2 sim2 sim $H2 && rco $1 $2 yard61 yard61 $Y && cp $1/hold_*.jsonl $2/; }
if [ ! -e $FAB/DONE ]; then rm -rf $FA $FAB
  ( rcoall $T72F $FA ) & a=$!; ( rcoall $FB $FAB ) & b=$!; wait $a || fail rcoA; wait $b || fail rcoAB; touch $FAB/DONE
fi
echo "rco done $(date)" >> $L; chk
REFN=$N/t59/out/sets; typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
mkdir -p res/fa res/allf
fa() { local VN=$1 F=$2 DX=draw/false_all_$1; rm -rf $DX
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY score74b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; }
allf() { local VN=$1 F=$2
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
sc() { local VN=$1 F=$2; [ -e logs/Q74SC_$VN.DONE ] || ./q74sc.sh $VN $F || return 1
  [ -e res/allf/frj_sim_photo_gen_$VN.json ] && return 0
  ( fa $VN $F ) & local a=$!; ( allf $VN $F ) & local b=$!; wait $a || return 1; wait $b || return 1; }
HSRC=$T72F sc T74a $FA || fail scA
OSRC=$PF/d1 PSRC=$PF/d0 sc T74b $FB || fail scB
HSRC=$FB OSRC=$PF/d1 PSRC=$PF/d0 sc T74 $FAB || fail scAB
echo "scoring done $(date)" >> $L
$PY falseall74.py T72 T74a T74b T74 >> $L 2>&1 || fail falseall
$PY mktab74.py T72 T74a T74b T74 > logs/mktab74.log 2>&1 || fail mktab
$PY $N/t69/birdhit69.py res/sets/score61_yard61_T72_C12_S3+S4.json res/sets/score61_yard61_T74a_C12_S3+S4.json res/sets/score61_yard61_T74b_C12_S3+S4.json res/sets/score61_yard61_T74_C12_S3+S4.json > res/bird_final.txt 2>&1
chk; echo "DONE $(date)" > logs/QF.DONE; echo "DONE $(date)" >> $L

#!/bin/zsh
# t78/q78.sh: ONE queue. (1) dev T78 full on tw/simdev/dP/dY -> res/dev_f78.txt; (2) finals: prop78 full (COV=1, TN=3) + relinked n1 (COV=0),
# n4 (item 4 off) -> oos72 -> dedupe -> hold78 (full GLS=1 TSF=1; n1 CVG=0; n3 GLS=0; n4 TSF=0) -> post78 (full OUT_F=T78 + OUT_S=T78n2;
# n1 OUT_P; n3/n4 OUT_F); (3) scoring, tables, flicker, classes, drawings, videos. Markers logs/Q78.DONE / Q78.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t78; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q78.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q78.DONE logs/Q78.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q78.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"; H76="$V72,PRA=0"; H78="$H76,GLS=1,TSF=1"
HOLD=$N/t78/hold78.py; PROP=$N/t78/prop78.py; POST=$N/t78/post78.py
FULLP="EIN=1,TL=1,SCV=1,HUG=1,PRS=1,TN=3"
chain() { local d0=$1 wk=$2 hp=$3 out=$4 scj=$5 s=$6; shift 6; mkdir -p $wk/d1 $wk/d2 $out
  IN=$d0 OUT=$wk/d1 LOG72=$wk/oos.jsonl $PY $N/t72/oos72.py $s $@ >> $L 2>>logs/oos.err &&
  MODE=dedupe IN=$wk/d1 OUT=$wk/d2 $PY $PROP $s $@ >> $L 2>&1 &&
  SCJ=$scj HP=$hp IN=$wk/d2 OUT=$out HLOG=$out/hold_$(basename $out)_$s.jsonl $PY $HOLD $s $@ > logs/h_$(basename $out)_$s.log 2>&1; }
# ---- (1) dev
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A ST TG IB; ST=(tw fresh59 dP dP dY dY simdev sim); TG=(tw "t59a_l_s280 t59b_l_s281" dP "t42v_l_s217 t42v_l_s233" dY "y60c_l_s603 y60f_l_s606" simdev "$SD")
IB=(tw $B/tw/main1/C12_S3+S4 dP $B/dP/main1/C12_S3+S4 dY $B/dY/main1/C12_S3+S4 simdev $SM)
DV=out/dev
pdev() { local k=$1 s=${ST[$1]}; local T=(${=TG[$1]})
  PP=$FULLP,COV=1 IN=${IB[$k]} OUT=$DV/p78/$k PLOG=$DV/prop78_$k.jsonl CANDLOG=$DV/cand78_$k.jsonl $PY $PROP $s $T >> $L 2>&1 &&
  chain $DV/p78/$k $DV/w78/$k $H78 $DV/h78/$k $DV/prop78_$k.jsonl $s $T &&
  IN=$DV/h78/$k OUT_F=$DV/f78/$k QLOG=$DV/post_f78_$k.jsonl $PY $POST $s $T >> $L 2>&1; }
if [ ! -e logs/ST_dev ]; then rm -rf $DV; mkdir -p $DV
  ( pdev simdev && pdev tw ) & a=$!; ( pdev dP && pdev dY ) & b=$!; wait $a || fail devA; wait $b || fail devB; touch logs/ST_dev; fi
if [ ! -e logs/ST_devsc ]; then mkdir -p $DV/f78; for k in tw simdev dP dY; do cp $DV/h78/$k/hold_*.jsonl $DV/f78/ 2>/dev/null; done
  HP=f78 ./q78dsc.sh f78 $DV/f78 || fail devdsc; touch logs/ST_devsc; fi
echo "dev done $(date)" >> $L; chk
# ---- (2) final
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t61e/out/final; F=out/final; PF=$F/pf
W="vs59rea_bedroom_carpet_walker_s310:50-100;t59d_l_s283:4780-4900"
fin() { local sub=$1 st=$2; shift 2
  [ -e $F/ST_prop_$sub ] || { mkdir -p $PF/full/$st $PF/n1/$st $PF/n4/$st
    PP=$FULLP,COV=1 WATCH=$W DBG75=$PF/dbg_$sub.pkl IN=$I/$st/main1/C12_S3+S4 OUT=$PF/full/$st PLOG=$PF/prop_$sub.jsonl CANDLOG=$PF/cand_$sub.jsonl PROPDUMP=$PF/dump/$sub $PY $PROP $st $@ >> $L 2>&1 &&
    PP=$FULLP,COV=0 MODE=relink PROPDUMP=$PF/dump/$sub IN=$I/$st/main1/C12_S3+S4 OUT=$PF/n1/$st PLOG=$PF/propn1_$sub.jsonl $PY $PROP $st $@ >> $L 2>&1 &&
    PP=$FULLP,EIN=0,TL=0,SCV=0,HUG=0,PRS=0,COV=0 MODE=relink PROPDUMP=$PF/dump/$sub IN=$I/$st/main1/C12_S3+S4 OUT=$PF/n4/$st PLOG=$PF/propn4_$sub.jsonl $PY $PROP $st $@ >> $L 2>&1 &&
    touch $F/ST_prop_$sub; } || return 1
  [ -e $F/ST_hold_$sub ] || { chain $PF/full/$st $F/w/full_$sub $H78 $F/h_T78/$st $PF/prop_$sub.jsonl $st $@ &&
    chain $PF/n1/$st $F/w/n1_$sub "$H78,CVG=0" $F/h_T78n1/$st $PF/propn1_$sub.jsonl $st $@ &&
    chain $PF/n4/$st $F/w/n4_$sub "$H76,GLS=1,TSF=0" $F/h_T78n4/$st $PF/propn4_$sub.jsonl $st $@ &&
    SCJ=$PF/prop_$sub.jsonl HP="$H76,GLS=0,TSF=1" IN=$F/w/full_$sub/d2 OUT=$F/h_T78n3/$st HLOG=$F/h_T78n3/$st/hold_n3_$sub.jsonl $PY $HOLD $st $@ > logs/h_n3_$sub.log 2>&1 &&
    rm -rf $F/w/n1_$sub/d2 $F/w/n4_$sub/d2 && touch $F/ST_hold_$sub; } || return 1
  [ -e $F/ST_post_$sub ] || { IN=$F/h_T78/$st OUT_F=$F/T78/$st OUT_S=$F/T78n2/$st QLOG=$F/post_T78_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    IN=$F/h_T78n1/$st OUT_P=$F/T78n1/$st QLOG=$F/post_T78n1_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    for v in n3 n4; do IN=$F/h_T78$v/$st OUT_F=$F/T78$v/$st QLOG=$F/post_T78${v}_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 || return 1; done && touch $F/ST_post_$sub; } || return 1; }
if [ ! -e $F/DONE ]; then mkdir -p $F/w
  ( fin fresh59 fresh59 $TW && fin sim1 sim $H1 && fin dP dP t42v_l_s233 ) & a=$!
  ( fin sim2 sim $H2 && fin yard61 yard61 $Y ) & b=$!
  wait $a || fail finA; wait $b || fail finB; touch $F/DONE; fi
echo "final done $(date)" >> $L; chk
# ---- (3) scoring
REFN=$N/t59/out/sets; typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
fa() { local VN=$1 FD=$2 DX=draw/false_all_$1; rm -rf $DX; mkdir -p res/fa
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $FD/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $FD/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$FD/yard61 $PY score78b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; rm -rf $DX; }
allf() { local VN=$1 FD=$2; mkdir -p res/allf
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $FD/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $FD/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
sc() { local VN=$1 FD=$2 HD=$3
  for s in fresh59 sim yard61 dP; do cp $HD/$s/hold_*.jsonl $FD/$s/ 2>/dev/null; cp $HD/$s/time_*.txt $FD/$s/ 2>/dev/null; done
  cp $HD/*/hold_*.jsonl $HD/ 2>/dev/null; mkdir -p $F/oost; cp $F/w/full_*/d1/time72_*.txt $F/oost/ 2>/dev/null
  [ -e logs/Q75SC_$VN.DONE ] || HSRC=$HD OSRC=$F/oost PSRC=$PF/full ./q78sc.sh $VN $FD || return 1
  [ -e res/allf/frj_sim_photo_gen_$VN.json ] && return 0
  ( fa $VN $FD ) & local a=$!; ( allf $VN $FD ) & local b=$!; wait $a || return 1; wait $b || return 1; }
for v in T78 T78n1 T78n2 T78n3 T78n4; do
  case $v in T78|T78n2) HD=$F/h_T78;; *) HD=$F/h_$v;; esac
  sc $v $F/$v $HD || fail sc_$v; done
echo "scoring done $(date)" >> $L
$PY falseall78.py T72 T76 T78 T78n1 T78n2 T78n3 T78n4 >> $L 2>&1 || fail falseall
$PY mktab78.py T76 T78 T78n1 T78n2 T78n3 T78n4 > logs/mktab78.log 2>&1 || fail mktab
$PY $N/t69/birdhit69.py res/sets/score61_yard61_T76_C12_S3+S4.json res/sets/score61_yard61_T78_C12_S3+S4.json > res/bird_final.txt 2>&1
for v in T78 T78n1 T78n2 T78n3 T78n4; do
  $PY flick78.py fresh59 fin_$v res/fl_twin_$v.json $N/t76/out/final_T76/fresh59 $F/$v/fresh59 -- $TW >> $L 2>>logs/fl.err || fail fl_$v
  $PY flick78.py sim fin_$v res/fl_sim_$v.json $N/t76/out/final_T76/sim $F/$v/sim -- ${SIM:|DEV2} >> $L 2>>logs/fl.err || fail fl_$v; done
chk
$PY - <<'PYE'
import json; d=json.load(open('res/changed77.json')); json.dump(dict(lost=d['lost']), open('res/lost_T78.json','w'))
PYE
BASEF=$N/t76/out/final_T76 LOSTJ=res/lost_T78.json $PY cls78.py res/changed77_list_T78.txt T78 $F/T78 res/cls_T78.json draw/classes_T78 6 > logs/cls_T78.log 2>&1 || echo "cls failed" >> $L
COLS="T76=$N/t76/out/final_T76,T78=$N/t78/$F/T78" $PY $N/t71/draw71.py res/changed77_list_T78.txt draw > logs/draw_changed.log 2>&1 || echo "draw failed" >> $L
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $N/t76/out/final_T76/$1 $F/T78/$1 $5 "T76" "T78" >> $L 2>&1 || return 1
  ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
mkdir -p draw/videos
vid sim vs59rea_bedroom_carpet_walker_s310 50 100 draw/videos/bedroom_carpet_walker_s310_50_100_T76_vs_T78.mp4 || echo "vid1 failed" >> $L
vid fresh59 t59d_l_s283 4780 4900 draw/videos/twin_s283_4780_4900_T76_vs_T78.mp4 || echo "vid2 failed" >> $L
vid fresh59 t59c_l_s282 3565 3684 draw/videos/flicker_t59c_l_s282_3565_3684_T76_vs_T78.mp4 || echo "vid3 failed" >> $L
rm -rf $F/w/*/d1 $F/w/*/d2 $DV/w78 $DV/p78; chk; echo "DONE $(date)" > logs/Q78.DONE; echo "DONE $(date)" >> $L

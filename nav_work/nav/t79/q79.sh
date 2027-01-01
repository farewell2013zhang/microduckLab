#!/bin/zsh
# t79/q79.sh: ONE queue, single heavy stream. (1) dev: prop full (+dump) -> relink n4 -> oos72 -> dedupe -> hold (T79: H78+OWNX=1; T78b: H76+GLS=1+TSF=0)
# -> post79 (T79: TP TPV PST; T78b: default STC+PER) on tw / simdev / dP / dY, dev scoring; (2) finals the same + ablation holds/posts;
# (3) scoring, tables, flicker, bird IoU, classes, drawings, videos, cleanup. Markers logs/Q79.DONE / Q79.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t79; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q79.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q79.DONE logs/Q79.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q79.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"; H76="$V72,PRA=0"; H78="$H76,GLS=1,TSF=1"
H79="$H78,OWNX=1"; H78B="$H76,GLS=1,TSF=0"
HOLD=$N/t79/hold79.py; PROP=$N/t79/prop79.py; POST=$N/t79/post79.py
FULLP="EIN=1,TL=1,SCV=1,HUG=1,PRS=1,TN=3"; N4P="$FULLP,EIN=0,TL=0,SCV=0,HUG=0,PRS=0,COV=0"
Q79="TP=1,TPV=1,PST=1"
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
  PP=$FULLP,COV=1 IN=${IB[$k]} OUT=$DV/p79/$k PLOG=$DV/prop79_$k.jsonl CANDLOG=$DV/cand79_$k.jsonl PROPDUMP=$DV/dump/$k $PY $PROP $s $T >> $L 2>&1 &&
  PP=$N4P MODE=relink PROPDUMP=$DV/dump/$k IN=${IB[$k]} OUT=$DV/p78b/$k PLOG=$DV/prop78b_$k.jsonl $PY $PROP $s $T >> $L 2>&1 &&
  chain $DV/p79/$k $DV/w79/$k $H79 $DV/h79/$k $DV/prop79_$k.jsonl $s $T &&
  chain $DV/p78b/$k $DV/w78b/$k $H78B $DV/h78b/$k $DV/prop78b_$k.jsonl $s $T &&
  QP=$Q79 IN=$DV/h79/$k OUT_F=$DV/f79/$k QLOG=$DV/post_f79_$k.jsonl $PY $POST $s $T >> $L 2>&1 &&
  IN=$DV/h78b/$k OUT_F=$DV/f78b/$k QLOG=$DV/post_f78b_$k.jsonl $PY $POST $s $T >> $L 2>&1; }
if [ ! -e logs/ST_dev ]; then rm -rf $DV; mkdir -p $DV
  for k in simdev tw dP dY; do pdev $k || fail dev_$k; done; touch logs/ST_dev; fi
if [ ! -e logs/ST_devsc ]; then
  for R in f79 f78b; do H=h79; [ $R = f78b ] && H=h78b; mkdir -p $DV/$R; for k in tw simdev dP dY; do cp $DV/$H/$k/hold_*.jsonl $DV/$R/ 2>/dev/null; done
    HP=$R ./q79dsc.sh $R $DV/$R || fail devdsc_$R; done; touch logs/ST_devsc; fi
echo "dev done $(date)" >> $L; chk
# ---- (2) final
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t61e/out/final; F=out/final; PF=$F/pf
fin() { local sub=$1 st=$2; shift 2
  [ -e $F/ST_prop_$sub ] || { mkdir -p $PF/full/$st $PF/n4/$st
    PP=$FULLP,COV=1 IN=$I/$st/main1/C12_S3+S4 OUT=$PF/full/$st PLOG=$PF/prop_$sub.jsonl CANDLOG=$PF/cand_$sub.jsonl PROPDUMP=$PF/dump/$sub $PY $PROP $st $@ >> $L 2>&1 &&
    PP=$N4P MODE=relink PROPDUMP=$PF/dump/$sub IN=$I/$st/main1/C12_S3+S4 OUT=$PF/n4/$st PLOG=$PF/propn4_$sub.jsonl $PY $PROP $st $@ >> $L 2>&1 &&
    rm -rf $PF/dump/$sub && touch $F/ST_prop_$sub; } || return 1
  [ -e $F/ST_hold_$sub ] || { chain $PF/full/$st $F/w/full_$sub $H79 $F/h_T79/$st $PF/prop_$sub.jsonl $st $@ &&
    chain $PF/n4/$st $F/w/n4_$sub $H78B $F/h_T78b/$st $PF/propn4_$sub.jsonl $st $@ &&
    SCJ=$PF/prop_$sub.jsonl HP="$H78" IN=$F/w/full_$sub/d2 OUT=$F/h_T79n3/$st HLOG=$F/h_T79n3/$st/hold_n3_$sub.jsonl $PY $HOLD $st $@ > logs/h_n3_$sub.log 2>&1 &&
    rm -rf $F/w/n4_$sub/d2 $F/w/full_$sub/d2 && touch $F/ST_hold_$sub; } || return 1
  [ -e $F/ST_post_$sub ] || { QP=$Q79 IN=$F/h_T79/$st OUT_F=$F/T79/$st QLOG=$F/post_T79_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    IN=$F/h_T78b/$st OUT_F=$F/T78b/$st QLOG=$F/post_T78b_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    QP=PST=1 IN=$F/h_T79/$st OUT_F=$F/T79n1/$st QLOG=$F/post_T79n1_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    QP=$Q79,PPL=1 IN=$F/h_T79/$st OUT_F=$F/T79p2/$st QLOG=$F/post_T79p2_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    QP=$Q79 IN=$F/h_T79n3/$st OUT_F=$F/T79n3/$st QLOG=$F/post_T79n3_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    QP=TP=1,TPV=1 IN=$F/h_T79/$st OUT_F=$F/T79n4/$st QLOG=$F/post_T79n4_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 && touch $F/ST_post_$sub; } || return 1; }
if [ ! -e $F/DONE ]; then mkdir -p $F/w
  fin fresh59 fresh59 $TW || fail fin_fresh59; chk; fin sim1 sim $H1 || fail fin_sim1; chk; fin sim2 sim $H2 || fail fin_sim2; chk
  fin dP dP t42v_l_s233 || fail fin_dP; fin yard61 yard61 $Y || fail fin_yard; touch $F/DONE; fi
echo "final done $(date)" >> $L; chk
# ---- (3) scoring
REFN=$N/t59/out/sets; typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
fa() { local VN=$1 FD=$2 DX=draw/false_all_$1; rm -rf $DX; mkdir -p res/fa
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $FD/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $FD/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$FD/yard61 $PY score79b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; rm -rf $DX; }
allf() { local VN=$1 FD=$2; mkdir -p res/allf
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $FD/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $FD/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
sc() { local VN=$1 FD=$2 HD=$3
  for s in fresh59 sim yard61 dP; do cp $HD/$s/hold_*.jsonl $FD/$s/ 2>/dev/null; cp $HD/$s/time_*.txt $FD/$s/ 2>/dev/null; done
  cp $HD/*/hold_*.jsonl $HD/ 2>/dev/null; mkdir -p $F/oost; cp $F/w/full_*/d1/time72_*.txt $F/oost/ 2>/dev/null
  [ -e logs/Q75SC_$VN.DONE ] || HSRC=$HD OSRC=$F/oost PSRC=$PF/full ./q79sc.sh $VN $FD || return 1
  [ -e res/allf/frj_sim_photo_gen_$VN.json ] && return 0
  fa $VN $FD || return 1; allf $VN $FD || return 1; }
for v in T78b T79 T79n1 T79p2 T79n3 T79n4; do
  case $v in T78b) HD=$F/h_T78b;; T79n3) HD=$F/h_T79n3;; *) HD=$F/h_T79;; esac
  sc $v $F/$v $HD || fail sc_$v; chk; done
echo "scoring done $(date)" >> $L
$PY falseall79.py T78b T79 T79n1 T79p2 T79n3 T79n4 >> $L 2>&1 || fail falseall
$PY mktab79.py T78b T79 T79n1 T79p2 T79n3 T79n4 > logs/mktab79.log 2>&1 || fail mktab
$PY birdiou79.py $F/T78b/yard61 $F/T79/yard61 T78b T79 > res/bird_iou.txt 2>&1
$PY birdiou79.py $N/t76/out/final_T76/yard61 $F/T79/yard61 T76 T79 > res/bird_iou_T76.txt 2>&1
for v in T79 T79n1 T79p2 T79n3 T79n4; do
  $PY flick79.py fresh59 fin_$v res/fl_twin_$v.json $F/T78b/fresh59 $F/$v/fresh59 -- $TW >> $L 2>>logs/fl.err || fail fl_$v
  $PY flick79.py sim fin_$v res/fl_sim_$v.json $F/T78b/sim $F/$v/sim -- ${SIM:|DEV2} >> $L 2>>logs/fl.err || fail fl_$v; done
chk
$PY - <<'PYE'
import json; d=json.load(open('res/changed77.json')); json.dump(dict(lost=d['lost']), open('res/lost_T79.json','w'))
PYE
BASEF=$N/t79/$F/T78b LOSTJ=res/lost_T79.json $PY cls79.py res/changed77_list_T79.txt T79 $F/T79 res/cls_T79.json draw/classes_T79 6 > logs/cls_T79.log 2>&1 || echo "cls failed" >> $L
COLS="T78b=$N/t79/$F/T78b,T79=$N/t79/$F/T79" $PY draw79.py res/changed77_list_T79.txt draw/changed > logs/draw_changed.log 2>&1 || echo "draw failed" >> $L
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $F/T78b/$1 $F/T79/$1 $5 "T78b" "T79" >> $L 2>&1 || return 1
  ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
mkdir -p draw/videos
vid fresh59 t59d_l_s283 4780 4900 draw/videos/twin_s283_4780_4900_T78b_vs_T79.mp4 || echo "vid1 failed" >> $L
vid sim vs59pho_s9003 70 166 draw/videos/photo_old_s9003_70_166_T78b_vs_T79.mp4 || echo "vid2 failed" >> $L
vid sim vs59seq_plain_crossing_s300 0 166 draw/videos/flicker_plain_crossing_s300_0_166_T78b_vs_T79.mp4 || echo "vid3 failed" >> $L
$PY diag/flkdec.py $F/T78b/sim vs59seq_plain_crossing_s300 vs59hld_cylinder_tile_pulsing_s303 vs59seq_wood_fast_s300 vs59hld_rival_on_wood_s303 vs59seq_tile_fast_s301 > res/flkdec_T78b.txt 2>&1
$PY diag/flkdec.py $F/T79/sim vs59seq_plain_crossing_s300 vs59hld_cylinder_tile_pulsing_s303 vs59seq_wood_fast_s300 vs59hld_rival_on_wood_s303 vs59seq_tile_fast_s301 > res/flkdec_T79.txt 2>&1
rm -rf $F/w/*/d1 $F/w/*/d2 $DV/w79 $DV/w78b $DV/p79 $DV/p78b $DV/dump; chk; echo "DONE $(date)" > logs/Q79.DONE; echo "DONE $(date)" >> $L

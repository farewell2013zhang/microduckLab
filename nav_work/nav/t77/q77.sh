#!/bin/zsh
# t77/q77.sh: ONE queue, decisions by pre-registered dev rules (decide77.py). (1) dev: T76 baseline chain (prop76) and T77 chains (prop77 full,
# TN=2 and relinked TN=3; hold77 MRC=1; post77 TCW=0 / TCW=1) on tw / simdev / dP / dY -> scores, audit, res/dev_decision.json;
# (2) final: prop77 full (+ relinked ablations n1 = item 1 off, n2 = item 2 off) -> oos72 -> dedupe -> hold77 (MRC=1; n3: MRC=0) -> post77
# (full: OUT_F, OUT_T = n5 item 5 off, OUT_C = n4 item 4 off); (3) scoring, flicker, tables, classes, drawings, videos.
# Markers logs/Q77.DONE / Q77.FAIL; stage marks logs/ST_*.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t77; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q77.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q77.DONE logs/Q77.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q77.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"; H76="$V72,PRA=0"; H77="$H76,MRC=1"
HOLD=$N/t77/hold77.py; PROP=$N/t77/prop77.py; P76=$N/t76/prop76.py; POST=$N/t77/post77.py
FULLP="EIN=1,TL=1,SCV=1,HUG=1,PRS=1"
# ---- (1) dev
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A ST TG IB; ST=(tw fresh59 dP dP dY dY simdev sim); TG=(tw "t59a_l_s280 t59b_l_s281" dP "t42v_l_s217 t42v_l_s233" dY "y60c_l_s603 y60f_l_s606" simdev "$SD")
IB=(tw $B/tw/main1/C12_S3+S4 dP $B/dP/main1/C12_S3+S4 dY $B/dY/main1/C12_S3+S4 simdev $SM)
DV=out/dev
# chain after the proposals: d0 -> oos72 -> dedupe -> hold (HP) -> out dir
chain() { local d0=$1 wk=$2 hp=$3 out=$4 s=$5; shift 5; mkdir -p $wk/d1 $wk/d2 $out
  IN=$d0 OUT=$wk/d1 LOG72=$wk/oos.jsonl $PY $N/t72/oos72.py $s $@ >> $L 2>>logs/oos.err &&
  MODE=dedupe IN=$wk/d1 OUT=$wk/d2 $PY $PROP $s $@ >> $L 2>&1 &&
  HP=$hp IN=$wk/d2 OUT=$out HLOG=$out/hold_$(basename $out)_$s.jsonl $PY $HOLD $s $@ > logs/h_$(basename $out)_$s.log 2>&1; }
pdev() { local k=$1 s=${ST[$1]}; local T=(${=TG[$1]})
  IN=${IB[$k]} OUT=$DV/p76/$k PLOG=$DV/prop76_$k.jsonl $PY $P76 $s $T >> $L 2>&1 &&
  chain $DV/p76/$k $DV/w76/$k $H76 $DV/b76/$k $s $T &&
  PP=$FULLP IN=${IB[$k]} OUT=$DV/p77/$k PLOG=$DV/prop77_$k.jsonl CANDLOG=$DV/cand77_$k.jsonl PROPDUMP=$DV/dump/$k $PY $PROP $s $T >> $L 2>&1 &&
  PP=$FULLP,TN=3 MODE=relink PROPDUMP=$DV/dump/$k IN=${IB[$k]} OUT=$DV/p77n3/$k PLOG=$DV/prop77n3_$k.jsonl $PY $PROP $s $T >> $L 2>&1 &&
  chain $DV/p77/$k $DV/w77/$k $H77 $DV/h77/$k $s $T &&
  chain $DV/p77n3/$k $DV/w77n3/$k $H77 $DV/h77n3/$k $s $T &&
  QP=TCW=0 IN=$DV/h77/$k OUT_F=$DV/q0/$k QLOG=$DV/post_q0_$k.jsonl $PY $POST $s $T >> $L 2>&1 &&
  QP=TCW=1 IN=$DV/h77/$k OUT_F=$DV/q1/$k QLOG=$DV/post_q1_$k.jsonl $PY $POST $s $T >> $L 2>&1 &&
  QP=TCW=0 IN=$DV/h77n3/$k OUT_F=$DV/q0n3/$k QLOG=$DV/post_q0n3_$k.jsonl $PY $POST $s $T >> $L 2>&1; }
if [ ! -e logs/ST_dev ]; then rm -rf $DV; mkdir -p $DV
  ( pdev simdev && pdev tw ) & a=$!; ( pdev dP && pdev dY ) & b=$!; wait $a || fail devA; wait $b || fail devB; touch logs/ST_dev; fi
echo "dev chains done $(date)" >> $L; chk
if [ ! -e logs/ST_devsc ]; then
  for v in b76 h77 h77n3 q0 q1 q0n3; do mkdir -p $DV/$v; for k in tw simdev dP dY; do mv $DV/$v/$k/hold_*.jsonl $DV/$v/ 2>/dev/null; done
    HP=$v ./q77dsc.sh $v $DV/$v || fail devdsc_$v; done
  $PY flick77.py fresh59 devfl res/devfl_tw.json $DV/b76/tw $DV/h77/tw $DV/h77n3/tw $DV/q0/tw $DV/q1/tw $DV/q0n3/tw -- t59a_l_s280 t59b_l_s281 >> $L 2>>logs/fl.err || fail fl
  $PY flick77.py sim devfl res/devfl_simdev.json $DV/b76/simdev $DV/h77/simdev $DV/h77n3/simdev $DV/q0/simdev $DV/q1/simdev $DV/q0n3/simdev -- $SD >> $L 2>>logs/fl.err || fail fl
  $PY flick77.py fresh59 devau res/devau_tw.json $DV/h77/tw $DV/q0/tw $DV/q1/tw -- t59a_l_s280 t59b_l_s281 >> $L 2>>logs/fl.err || fail fl
  $PY flick77.py sim devau res/devau_simdev.json $DV/h77/simdev $DV/q0/simdev $DV/q1/simdev -- $SD >> $L 2>>logs/fl.err || fail fl
  $PY decide77.py > res/dev_decision.txt 2>&1 || fail decide; touch logs/ST_devsc; fi
# parent decision 2026-12-31: TN=3, TCW=0 fixed (decide77 output kept for the record); SCV acceptance gate (option a) on q0n3 = T77 full
TN=3; TCW=0
$PY gate77.py > res/dev_gate.txt 2>&1 || fail gate_SCV_not_accepted
echo "dev decision TN=$TN TCW=$TCW $(date)" >> $L; chk
# ---- (2) final
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t61e/out/final; F=out/final; PF=$F/pf
W="vs59rea_bedroom_carpet_walker_s310:50-100;t59d_l_s283:4780-4900"
QPF="TCW=$TCW"
fin() { local sub=$1 st=$2; shift 2
  [ -e $F/ST_prop_$sub ] || { mkdir -p $PF/full/$st $PF/n1/$st $PF/n2/$st
    PP=$FULLP,TN=$TN WATCH=$W IN=$I/$st/main1/C12_S3+S4 OUT=$PF/full/$st PLOG=$PF/prop_$sub.jsonl CANDLOG=$PF/cand_$sub.jsonl PROPDUMP=$PF/dump/$sub $PY $PROP $st $@ >> $L 2>&1 &&
    PP=$FULLP,TN=$TN,EIN=0,TL=0 MODE=relink PROPDUMP=$PF/dump/$sub IN=$I/$st/main1/C12_S3+S4 OUT=$PF/n1/$st PLOG=$PF/propn1_$sub.jsonl $PY $PROP $st $@ >> $L 2>&1 &&
    PP=$FULLP,TN=$TN,SCV=0,HUG=0,PRS=0 MODE=relink PROPDUMP=$PF/dump/$sub IN=$I/$st/main1/C12_S3+S4 OUT=$PF/n2/$st PLOG=$PF/propn2_$sub.jsonl $PY $PROP $st $@ >> $L 2>&1 &&
    touch $F/ST_prop_$sub; } || return 1
  [ -e $F/ST_hold_$sub ] || { chain $PF/full/$st $F/w/full_$sub $H77 $F/h_T77/$st $st $@ && chain $PF/n1/$st $F/w/n1_$sub $H77 $F/h_T77n1/$st $st $@ &&
    chain $PF/n2/$st $F/w/n2_$sub $H77 $F/h_T77n2/$st $st $@ && HP=$H76 IN=$F/w/full_$sub/d2 OUT=$F/h_T77n3/$st HLOG=$F/h_T77n3/$st/hold_n3_$sub.jsonl $PY $HOLD $st $@ > logs/h_n3_$sub.log 2>&1 &&
    rm -rf $F/w/n1_$sub/d2 $F/w/n2_$sub/d2 && touch $F/ST_hold_$sub; } || return 1
  [ -e $F/ST_post_$sub ] || { QP=$QPF IN=$F/h_T77/$st OUT_F=$F/T77/$st OUT_T=$F/T77n5/$st OUT_C=$F/T77n4/$st QLOG=$F/post_T77_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 &&
    for v in n1 n2 n3; do QP=$QPF IN=$F/h_T77$v/$st OUT_F=$F/T77$v/$st QLOG=$F/post_T77${v}_$sub.jsonl $PY $POST $st $@ >> $L 2>&1 || return 1; done && touch $F/ST_post_$sub; } || return 1; }
if [ ! -e $F/DONE ]; then mkdir -p $F/w
  ( fin fresh59 fresh59 $TW && fin sim1 sim $H1 && fin dP dP t42v_l_s233 ) & a=$!
  ( fin sim2 sim $H2 && fin yard61 yard61 $Y ) & b=$!
  wait $a || fail finA; wait $b || fail finB; touch $F/DONE; fi
echo "final done $(date)" >> $L; chk
# ---- (3) scoring (hold logs + time files: copied from the hold dirs; prop time = the full prop run for every variant)
REFN=$N/t59/out/sets; typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
fa() { local VN=$1 FD=$2 DX=draw/false_all_$1; rm -rf $DX; mkdir -p res/fa
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $FD/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $FD/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$FD/yard61 $PY score76b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; rm -rf $DX; }
allf() { local VN=$1 FD=$2; mkdir -p res/allf
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $FD/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $FD/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
sc() { local VN=$1 FD=$2 HD=$3
  cp $HD/*/hold_*.jsonl $HD/ 2>/dev/null; mkdir -p $F/oost; cp $F/w/full_*/d1/time72_*.txt $F/oost/ 2>/dev/null
  [ -e logs/Q75SC_$VN.DONE ] || HSRC=$HD OSRC=$F/oost PSRC=$PF/full ./q77sc.sh $VN $FD || return 1
  [ -e res/allf/frj_sim_photo_gen_$VN.json ] && return 0
  ( fa $VN $FD ) & local a=$!; ( allf $VN $FD ) & local b=$!; wait $a || return 1; wait $b || return 1; }
for v in T77 T77n1 T77n2 T77n3 T77n4 T77n5; do
  case $v in T77|T77n4|T77n5) HD=$F/h_T77;; *) HD=$F/h_$v;; esac
  sc $v $F/$v $HD || fail sc_$v; done
echo "scoring done $(date)" >> $L
$PY falseall77.py T72 T76 T77 T77n1 T77n2 T77n3 T77n4 T77n5 >> $L 2>&1 || fail falseall
$PY mktab77.py T76 T77 T77n1 T77n2 T77n3 T77n4 T77n5 > logs/mktab77.log 2>&1 || fail mktab
cp res/t77_main_table.md res/t77_main_table_vsT76.md; cp res/changed77.json res/changed77_vsT76.json
$PY $N/t69/birdhit69.py res/sets/score61_yard61_T76_C12_S3+S4.json res/sets/score61_yard61_T77_C12_S3+S4.json > res/bird_final.txt 2>&1
# flicker metric: twin + sim, T76 vs each variant
for v in T77 T77n1 T77n2 T77n3 T77n4 T77n5; do
  $PY flick77.py fresh59 fin_$v res/fl_twin_$v.json $N/t76/out/final_T76/fresh59 $F/$v/fresh59 -- $TW >> $L 2>>logs/fl.err || fail fl_$v
  $PY flick77.py sim fin_$v res/fl_sim_$v.json $N/t76/out/final_T76/sim $F/$v/sim -- ${SIM:|DEV2} >> $L 2>>logs/fl.err || fail fl_$v; done
chk
# ---- classes, drawings, videos (T76 vs T77)
$PY - <<'PYE'
import json; d=json.load(open('res/changed77.json')); json.dump(dict(lost=d['lost']), open('res/lost_T77.json','w'))
PYE
BASEF=$N/t76/out/final_T76 LOSTJ=res/lost_T77.json $PY cls77.py res/changed77_list_T77.txt T77 $F/T77 res/cls_T77.json draw/classes_T77 6 > logs/cls_T77.log 2>&1 || fail cls
COLS="T76=$N/t76/out/final_T76,T77=$N/t77/$F/T77" $PY $N/t71/draw71.py res/changed77_list_T77.txt draw > logs/draw_changed.log 2>&1 || fail drawch
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $N/t76/out/final_T76/$1 $F/T77/$1 $5 "T76" "T77" >> $L 2>&1 || return 1
  ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
mkdir -p draw/videos
vid sim vs59rea_bedroom_carpet_walker_s310 50 100 draw/videos/bedroom_carpet_walker_s310_50_100_T76_vs_T77.mp4 || fail vid1
vid fresh59 t59d_l_s283 4780 4900 draw/videos/twin_s283_4780_4900_T76_vs_T77.mp4 || fail vid2
read FS FT FA FB <<< "$($PY pickflick77.py)"; echo "flicker video pick $FS $FT $FA $FB" >> $L
vid $FS $FT $FA $FB draw/videos/flicker_${FT}_${FA}_${FB}_T76_vs_T77.mp4 || fail vid3
rm -rf $F/w/*/d1 $F/w/*/d2 $DV/w76 $DV/w77 $DV/w77n3 $DV/p76 $DV/p77n3; chk; echo "DONE $(date)" > logs/Q77.DONE; echo "DONE $(date)" >> $L

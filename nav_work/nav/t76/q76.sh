#!/bin/zsh
# t76/q76.sh: ONE queue (no decisions inside). (1) dev r1: prop76 -> oos72 -> dedupe -> hold76 (V72 + GRM=0,PRA=0) on tw / simdev / dP / dY
# -> res/dev_b_r1.txt; (2) untuned final T76 (same flags) -> out/final_T76; (3) ablation T72g0 = T72 det72 -> hold76 V72+GRM=0 (growth not
# motion; baseline unchanged otherwise) -> out/final_T72g0; (4) scoring (q76sc, false_all, ALLF) T76 + T72g0, falseall76, mktab76 T72 T75 T76
# and T72 T72g0; bird; (5) cls76 for T76; draw changed frames (original | T72 | T76); videos. Markers logs/Q76.DONE / Q76.FAIL; stage marks logs/ST_*.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t76; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q76.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q76.DONE logs/Q76.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q76.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1"; H76="$V72,PRA=0"; export PP=""
HOLD=$N/t76/hold76.py; PROP=$N/t76/prop76.py
# ---- (1) dev r1
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A ST TG IB; ST=(tw fresh59 dP dP dY dY simdev sim); TG=(tw "t59a_l_s280 t59b_l_s281" dP "t42v_l_s217 t42v_l_s233" dY "y60c_l_s603 y60f_l_s606" simdev "$SD")
IB=(tw $B/tw/main1/C12_S3+S4 dP $B/dP/main1/C12_S3+S4 dY $B/dY/main1/C12_S3+S4 simdev $SM)
R=r1; P=out/dev/p_$R; Bo=out/dev/b_$R
pdev() { IN=${IB[$1]} OUT=$P/d0/$1 PLOG=$P/prop_$1.jsonl CANDLOG=$P/cand_$1.jsonl $PY $PROP ${ST[$1]} ${=TG[$1]} >> $L 2>&1 &&
         IN=$P/d0/$1 OUT=$P/d1/$1 LOG72=$P/oos_$1.jsonl $PY $N/t72/oos72.py ${ST[$1]} ${=TG[$1]} >> $L 2>>logs/oos.err &&
         MODE=dedupe IN=$P/d1/$1 OUT=$P/d2/$1 $PY $PROP ${ST[$1]} ${=TG[$1]} >> $L 2>&1 &&
         HP=$H76 IN=$P/d2/$1 OUT=$Bo/$1 HLOG=$Bo/hold_$1.jsonl $PY $HOLD ${ST[$1]} ${=TG[$1]} > logs/h_b${R}_$1.log 2>&1; }
if [ ! -e logs/ST_dev ]; then rm -rf $P $Bo; mkdir -p $P $Bo
  ( pdev simdev && pdev tw ) & a=$!; ( pdev dP && pdev dY ) & b=$!; wait $a || fail devA; wait $b || fail devB
  HP=$H76 ./q76dsc.sh b_$R $Bo || fail devdsc
  cat $P/d0/*/time75_*.txt | awk '{t+=$1;n+=$2} END {printf "prop76 %.1f s over %d frames = %.1f ms/frame\n", t, n, 1000*t/n}' > res/devtime_$R.txt
  cat $P/prop_*.jsonl | grep '"rej"' > res/devrej_$R.txt; rm -rf $P/d1 $P/d2; touch logs/ST_dev; fi
echo "dev done $(date)" >> $L; chk
# ---- (2) final T76, (3) T72g0
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t61e/out/final; PF=out/pf; FB=out/final_T76; G0=out/final_T72g0
W="vs59rea_bedroom_carpet_walker_s310:50-100;t59d_l_s283:4780-4900;vs59phg_s9100:20-90;vs59seq_wood_circle_s300:100-130"
prop() { local sub=$1 st=$2; shift 2; mkdir -p $PF/d0/$st $PF/d1/$st $PF/d2/$st $FB/$st
  WATCH=$W IN=$I/$st/main1/C12_S3+S4 OUT=$PF/d0/$st PLOG=$PF/prop_$sub.jsonl CANDLOG=$PF/cand_$sub.jsonl DBG75=$PF/dbg_$sub.pkl $PY $PROP $st $@ >> $L 2>&1 &&
  IN=$PF/d0/$st OUT=$PF/d1/$st LOG72=$PF/oos_$sub.jsonl $PY $N/t72/oos72.py $st $@ >> $L 2>>logs/oos.err &&
  MODE=dedupe IN=$PF/d1/$st OUT=$PF/d2/$st $PY $PROP $st $@ >> $L 2>&1 &&
  HP=$H76 IN=$PF/d2/$st OUT=$FB/$st HLOG=$FB/hold_$sub.jsonl $PY $HOLD $st $@ > logs/h_fb_$sub.log 2>&1; }
g0() { local sub=$1 st=$2; shift 2; mkdir -p $G0/$st; HP="$V72,GRM=0" IN=$N/t72/out/det72/$st OUT=$G0/$st HLOG=$G0/hold_$sub.jsonl $PY $HOLD $st $@ > logs/h_g0_$sub.log 2>&1; }
if [ ! -e $FB/DONE ]; then rm -rf $PF $FB
  ( prop fresh59 fresh59 $TW && prop sim1 sim $H1 && prop dP dP t42v_l_s233 ) & a=$!
  ( prop sim2 sim $H2 && prop yard61 yard61 $Y ) & b=$!
  wait $a || fail propA; wait $b || fail propB; touch $FB/DONE; fi
echo "T76 done $(date)" >> $L; chk
if false; then
  ( g0 fresh59 fresh59 $TW && g0 sim1 sim $H1 && g0 dP dP t42v_l_s233 ) & a=$!; ( g0 sim2 sim $H2 && g0 yard61 yard61 $Y ) & b=$!
  wait $a || fail g0A; wait $b || fail g0B; touch $G0/DONE; fi
echo "T72g0 done $(date)" >> $L; chk
# ---- (4) scoring
REFN=$N/t59/out/sets; typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
fa() { local VN=$1 F=$2 DX=draw/false_all_$1; rm -rf $DX
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY score76b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; rm -rf $DX; }
allf() { local VN=$1 F=$2
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
sc() { local VN=$1 F=$2; [ -e logs/Q75SC_$VN.DONE ] || ./q76sc.sh $VN $F || return 1
  [ -e res/allf/frj_sim_photo_gen_$VN.json ] && return 0
  ( fa $VN $F ) & local a=$!; ( allf $VN $F ) & local b=$!; wait $a || return 1; wait $b || return 1; }
OSRC=$PF/d1 PSRC=$PF/d0 sc T76 $FB || fail scT76
: # T72g0 ablation dropped (user reverted the growth correction)
echo "scoring done $(date)" >> $L
$PY falseall76.py T72 T75 T76 >> $L 2>&1 || fail falseall
: # no T72g0 table
$PY mktab76.py T72 T75 T76 > logs/mktab76.log 2>&1 || fail mktab
$PY $N/t69/birdhit69.py res/sets/score61_yard61_T72_C12_S3+S4.json res/sets/score61_yard61_T75_C12_S3+S4.json res/sets/score61_yard61_T76_C12_S3+S4.json > res/bird_final.txt 2>&1
chk
# ---- (5) classification, drawings, videos
$PY - <<'PYE'
import json; d=json.load(open('res/changed76.json')); json.dump(dict(lost=d['lost']), open('res/lost_T76.json','w'))
PYE
LOSTJ=res/lost_T76.json $PY cls76.py res/changed76_list_T76.txt T76 out/final_T76 res/cls_T76.json draw/classes_T76 6 > logs/cls_T76.log 2>&1 || fail cls
COLS="T72=$N/t72/out/final_T72,T76=$N/t76/out/final_T76" $PY $N/t71/draw71.py res/changed76_list_T76.txt draw > logs/draw_changed.log 2>&1 || fail drawch
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $N/t72/out/final_T72/$1 out/final_T76/$1 $5 "T72" "T76" >> $L 2>&1 || return 1
  ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
mkdir -p draw/videos
vid sim vs59rea_bedroom_carpet_walker_s310 50 100 draw/videos/bedroom_carpet_walker_s310_50_100_T72_vs_T76.mp4 || fail vid1
vid fresh59 t59d_l_s283 4780 4900 draw/videos/twin_s283_4780_4900_T72_vs_T76.mp4 || fail vid2
rm -rf $PF/d1 $PF/d2; chk; echo "DONE $(date)" > logs/Q76.DONE; echo "DONE $(date)" >> $L

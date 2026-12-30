#!/bin/zsh
# T72 untuned final: $1 = extra hold flags (e.g. MSPL=0). (1) oos72 GB on -> out/det72, GB off -> out/det72nb; (2) q72fb T72 / T72nb (hold72
# STA=1,VEB=1); (3) false_all (dsc70b / score72b); (4) ALLF dumps, mktab72 T71b T72nb T72, GB keep classes, bird; (5) drawings + videos.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qf.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QF.DONE logs/QF.FAIL
fail() { echo "FAIL $* $(date)" > logs/QF.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
echo "start $(date) extra=$1" >> $L; chk
V72="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1,STA=1,VEB=1${1:+,$1}"
REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=$N/t61e/out/final
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
oos() { local X=out/$1; rm -rf $X; for s in fresh59 sim dP yard61; do mkdir -p $X/$s/main1; done
  ( IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/fresh59/main1/C12_S3+S4 LOG72=$X/oos_fresh59.jsonl $PY oos72.py fresh59 $TW >> $L 2>>logs/oos.err &&
    IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG72=$X/oos_sim1.jsonl $PY oos72.py sim $H1 >> $L 2>>logs/oos.err &&
    IN=$I/dP/main1/C12_S3+S4 OUT=$X/dP/main1/C12_S3+S4 LOG72=$X/oos_dP.jsonl $PY oos72.py dP t42v_l_s233 >> $L 2>>logs/oos.err ) & a=$!
  ( IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG72=$X/oos_sim2.jsonl $PY oos72.py sim $H2 >> $L 2>>logs/oos.err &&
    IN=$I/yard61/main1/C12_S3+S4 OUT=$X/yard61/main1/C12_S3+S4 LOG72=$X/oos_yard61.jsonl $PY oos72.py yard61 $Y >> $L 2>>logs/oos.err ) & b=$!
  wait $a || return 1; wait $b || return 1; }
oos det72 || fail oos72; echo "oos det72 done $(date)" >> $L
P72="GB=0" oos det72nb || fail oos72nb; echo "oos det72nb done $(date)" >> $L; chk
DETD=det72 ./q72fb.sh "$V72" T72 || fail fbT72; chk
DETD=det72nb ./q72fb.sh "$V72" T72nb || fail fbT72nb; chk
fa() { local VN=$1 F=$2 DX=draw/false_all_$1; rm -rf $DX
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY score72b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; }
( fa T72 out/final_T72 ) & a=$!; ( fa T72nb out/final_T72nb ) & b=$!; wait $a || fail faT72; wait $b || fail faT72nb
$PY falseall72.py T71b T72nb T72 >> $L 2>&1 || fail falseall
$PY $N/t69/birdhit69.py res/sets/score61_yard61_T71b_C12_S3+S4.json res/sets/score61_yard61_T72nb_C12_S3+S4.json res/sets/score61_yard61_T72_C12_S3+S4.json > res/bird_final.txt 2>&1
echo "fa done $(date)" >> $L
allf() { local VN=$1 F=$2
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
( allf T72 out/final_T72 ) & a=$!; ( allf T72nb out/final_T72nb ) & b=$!; wait $a || fail allfA; wait $b || fail allfB
$PY mktab72.py T71b T72nb T72 > logs/mktab72.log 2>&1 || fail mktab
X=out/det72; G=""
for s in fresh59 sim1 sim2 yard61; do st=${s%[12]}; G="$G $st:$X/oos_$s.jsonl:$I/$st/main1/C12_S3+S4"; done
$PY gbclass72.py res/gb_keep_final.json draw/gb_keep ${=G} > logs/gbclass.log 2>&1 || echo "gbclass failed" >> $L
$PY mrgchk72.py 40 > logs/mrgchk.log 2>&1 || echo "mrgchk failed" >> $L
echo "tables done $(date)" >> $L
COLS="T71b=$N/t71/out/final_T71b,T72=$N/t72/out/final_T72" $PY $N/t71/draw71.py res/changed72_list.txt draw > logs/draw_changed.log 2>&1 || fail drawch
T72F=out/final_T72/sim $PY mrgcase72.py > logs/mrgcase.log 2>&1
mkdir -p draw/videos
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $N/t71/out/final_T71b/$1 out/final_T72/$1 $5 "T71b" "T72" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
vid fresh59 t59c_l_s282 3490 3540 draw/videos/twin_s282_3490_3540_T71b_vs_T72.mp4
vid fresh59 t59d_l_s283 4830 4870 draw/videos/twin_s283_4830_4870_T71b_vs_T72.mp4
chk
echo "DONE $(date)" > logs/QF.DONE; echo "DONE $(date)" >> $L

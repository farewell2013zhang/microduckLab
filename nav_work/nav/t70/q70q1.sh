#!/bin/zsh
# t70/q70q1.sh: T70 queue 1, no decisions inside. (1) dev r0 (T69 flags on hold70 = identity vs t69 dev_r1) and r1 (T70);
# (2) finals T70 (CRM+MRG+STP), T70c (CRM+STP), T70s (T69+STP) via q70f.sh; (3) false_all of the finals (dsc70 / score70 ALLF; T70 extra
# false frames drawn into draw/false_all_T70); (4) mktab70 (T66c T69 T70 T70c T70s), bird; (5) pictures (camo_wood s304, bird) and videos
# original | T69 | T70 (never overwrite, decode check). Markers logs/Q1.DONE | logs/Q1.FAIL; log logs/q1.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t70; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q1.log; T6=$N/t66
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q1.DONE logs/Q1.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q1.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
B69="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1"
V69="$B69,CRV=1"; V70="$B69,CRM=1,MRG=1,STP=1"; V70c="$B69,CRM=1,STP=1"; V70s="$B69,CRV=1,STP=1"
./q70d.sh r0 "$V69" || fail r0; chk
diff <(grep -v "ms/frame\|s over\|^HP\|^T69 steps" $N/t69/res/dev_r1.txt) <(grep -v "ms/frame\|s over\|^HP\|^T69 steps" res/dev_r0.txt) > logs/r0_diff.txt && echo "r0 identical to t69 r1" >> $L || echo "r0 DIFFERS from t69 r1 (logs/r0_diff.txt)" >> $L
./q70d.sh r1 "$V70" || fail r1; chk
echo "dev done $(date)" >> $L
for vv in T70:$V70 T70c:$V70c T70s:$V70s; do ./q70f.sh "${vv#*:}" ${vv%%:*} || fail final_${vv%%:*}; chk; done
echo "finals done $(date)" >> $L
TW=(t59c_l_s282 t59d_l_s283); SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
fa() { VN=$1; F=out/final_$VN; DX=$2
  ALLF=1 DRAWX=$DX VNAME=$VN $PY dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY score70.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; }
( fa T70 draw/false_all_T70 ) & a=$!; ( fa T70c "" && fa T70s "" ) & b=$!
wait $a || fail faA; wait $b || fail faB
$PY falseall70.py T61e T62 T63 T65 T66c T69 T70 T70c T70s >> $L 2>&1 || echo "falseall failed" >> $L
cp res/false_all.md res/false_all_with_T70.md
$PY mktab70.py T66c T69 T70 T70c T70s > logs/mktab70.log 2>&1 || echo "mktab failed" >> $L
$PY $N/t69/birdhit69.py $N/t69/res/sets/score61_yard61_T69_C12_S3+S4.json res/sets/score61_yard61_T70_C12_S3+S4.json res/sets/score61_yard61_T70c_C12_S3+S4.json res/sets/score61_yard61_T70s_C12_S3+S4.json > res/bird_final.txt 2>&1
C9=$N/t69/out/final_T69; P=draw/final_probe; mkdir -p $P
{ $PY $T6/cmp65.py sim vs59hld_camo_wood_s304 0 30 2 $C9/sim out/final_T70/sim $P/sim_camo_wood_s304_0_30_T69_vs_T70.jpg T69 T70
  $PY ../t67/crops.py yard61 y61c_l_s603 140-212:2 $P/yard_y61c_bird_140_212_T69_vs_T70.jpg $C9/yard61 out/final_T70/yard61
  $PY $T6/cmp65.py sim vs59rea_boxes_tile_cardboard_s321 50 70 4 $C9/sim out/final_T70/sim $P/sim_s321_boxes_50_70_T69_vs_T70.jpg T69 T70
  $PY ../t67/crops.py yard61 y61h_l_s608 737-753:2 $P/yard_y61h_745_T69_vs_T70.jpg $C9/yard61 out/final_T70/yard61; } > logs/final_probe.log 2>&1
echo "pictures done $(date)" >> $L
mkdir -p draw/videos
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $T6/video61e.py $1 $2 $3 $4 $C9/$6 out/final_T70/$6 $5 "T69" "T70" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string -of csv=p=0 $5)" >> $L; }
vid yard61 y61c_l_s603 140 212 draw/videos/yard_y61c_s603_bird_140_212_T69_vs_T70.mp4 yard61
vid sim vs59hld_camo_wood_s304 0 60 draw/videos/sim_camo_wood_s304_0_60_T69_vs_T70.mp4 sim
chk
echo "DONE $(date)" > logs/Q1.DONE; echo "DONE $(date)" >> $L

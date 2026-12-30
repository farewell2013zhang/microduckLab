#!/bin/zsh
# t69/q69q1.sh: T69 queue 1, no decisions inside: (1) segmentation probe pictures p7; (2) dev r0 (identity SHO=1), r1 (T69), r1n (T69 without
# tex RQ candidates); (3) final untuned T69 + T69n (q69f.sh); (4) T68a artifacts copied, mktab69 T68a T69 T69n; (5) pictures (bird crops, wrong
# re-acquisitions); (6) videos original | T66c | T69 (never overwrite, ffmpeg decode check). Markers logs/Q1.DONE | logs/Q1.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t69; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q1.log; T6=$N/t66
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q1.DONE logs/Q1.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q1.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
V69="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRV=1"; V69n="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=0,RQO=1,RQSAT=1,STS=1,CRV=1"
$PY probe69.py draw/probe/p7 yard61:y61c_l_s603:150:0 yard61:y61c_l_s603:170:0 yard61:y61c_l_s603:190:0 yard61:y61b_l_s602:326:0 yard61:y61h_l_s608:745:1 \
  sim:vs59rea_boxes_tile_cardboard_s321:60 sim:vs59seq_carpet_rolling_s300:60 sim:vs59seq_tile_fast_s301:80 sim:vs59phg_s9100:61 > logs/probe_p7.log 2>&1 || fail probe
./q69d.sh r0 "SHO=1" || fail r0; chk
./q69d.sh r1 "$V69" || fail r1; chk
./q69d.sh r1n "$V69n" || fail r1n; chk
echo "dev done $(date)" >> $L
./q69f.sh "$V69" T69 || fail final_T69; chk
./q69f.sh "$V69n" T69n || fail final_T69n; chk
echo "finals done $(date)" >> $L
for x in $N/t68/res/sets/*T68a_C12_S3+S4*; do cp $x res/sets/; done; cp $N/t68/res/hc_final_T68a_* $N/t68/res/rq_final_T68a_* $N/t68/res/hc_wrong_T68a_* res/ 2>/dev/null
$PY mktab69.py T68a T69 T69n > logs/mktab69.log 2>&1 || echo "mktab failed" >> $L
$PY birdhit69.py res/sets/score61_yard61_T69_C12_S3+S4.json res/sets/score61_yard61_T69n_C12_S3+S4.json res/sets/score61_yard61_T68a_C12_S3+S4.json $N/t67/res/sets/score61_yard61_T66c_rescore.json > res/bird_final.txt 2>&1
C6=$T6/out/final_T66c; P=draw/final_probe; mkdir -p $P
{ for v in T69 T69n; do $PY ../t67/crops.py yard61 y61c_l_s603 140-212:2 $P/yard_y61c_bird_140_212_T66c_vs_$v.jpg $C6/yard61 out/final_$v/yard61; done
  K=1 $PY ../t67/crops.py yard61 y61h_l_s608 730-764:2 $P/yard_y61h_a1_730_T66c_vs_T69.jpg $C6/yard61 out/final_T69/yard61
  $PY $T6/cmp65.py sim vs59phg_s9100 40 110 3 $C6/sim out/final_T69/sim $P/sim_phg_s9100_T66c_vs_T69.jpg T66c T69
  for v in T69 T69n; do $PY drawrq69.py $v; done; } > logs/final_probe.log 2>&1
echo "pictures done $(date)" >> $L
mkdir -p draw/videos; C8=out/final_T69
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $T6/video61e.py $1 $2 $3 $4 $C6/$6 $C8/$6 $5 "T66c" "T69" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string -of csv=p=0 $5)" >> $L; }
vid yard61 y61c_l_s603 140 212 draw/videos/yard_y61c_s603_bird_140_212_T66c_vs_T69.mp4 yard61
vid yard61 y61h_l_s608 728 766 draw/videos/yard_y61h_s608_animal1_728_766_T66c_vs_T69.mp4 yard61
vid sim vs59seq_tile_fast_s301 0 166 draw/videos/sim_s301_tile_fast_0_166_T66c_vs_T69.mp4 sim
chk
echo "DONE $(date)" > logs/Q1.DONE; echo "DONE $(date)" >> $L

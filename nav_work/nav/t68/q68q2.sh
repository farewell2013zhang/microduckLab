#!/bin/zsh
# t68/q68q2.sh: T68 queue 2, no decisions inside: (1) dev round 2 (multi-cue re-acquisition cost): r2a (RQ), r2b (DH+DG), r2 (both);
# (2) final untuned T68a / T68b / T68 (q68f.sh); (3) mktab68; (4) final probe pictures; (5) wrong re-acquisition drawings; (6) videos
# original | T66c | T68 (never overwrite, ffmpeg decode check). Markers logs/Q2.DONE | logs/Q2.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t68; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q2.log; T6=$N/t66
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q2.DONE logs/Q2.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q2.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
./q68d.sh r2a "SHO=1,RQ=1" || fail r2a
./q68d.sh r2b "SHO=1,DH=1,DG=1" || fail r2b
./q68d.sh r2 "SHO=1,RQ=1,DH=1,DG=1" || fail r2; chk
echo "dev done $(date)" >> $L
./q68f.sh "SHO=1,RQ=1" T68a || fail final_T68a; chk
./q68f.sh "SHO=1,DH=1,DG=1" T68b || fail final_T68b; chk
./q68f.sh "SHO=1,RQ=1,DH=1,DG=1" T68 || fail final_T68; chk
echo "finals done $(date)" >> $L
$PY mktab68.py T68a T68b T68 > logs/mktab68.log 2>&1 || fail mktab
C6=$T6/out/final_T66c; P=draw/final_probe; mkdir -p $P
{ for v in T68a T68; do $PY ../t67/crops.py yard61 y61c_l_s603 140-212:2 $P/yard_y61c_bird_140_212_T66c_vs_$v.jpg $C6/yard61 out/final_$v/yard61; done
  for x in "y61h_l_s608:1:730-764:2" "y61a_l_s601:2:1096-1132:2" "y61b_l_s602:0:312-340:2" "y61a_l_s601:1:616-650:2" "y61h_l_s608:0:310-338:2"; do
    tg=${x%%:*}; r=${x#*:}; k=${r%%:*}; fr=${r#*:}
    K=$k $PY ../t67/crops.py yard61 $tg $fr $P/yard_${tg}_a${k}_${fr%%:*}_T66c_vs_T68.jpg $C6/yard61 out/final_T68/yard61; done
  for v in T68b T68; do
    $PY $T6/cmp65.py sim vs59seq_wood_fast_s300 0 166 4 $C6/sim out/final_$v/sim $P/sim_wood_fast_s300_T66c_vs_$v.jpg T66c $v
    $PY $T6/cmp65.py sim vs59seq_tile_fast_s301 0 166 4 $C6/sim out/final_$v/sim $P/sim_tile_fast_s301_T66c_vs_$v.jpg T66c $v; done
  for v in T68a T68; do $PY drawrq68.py $v; done; } > logs/final_probe.log 2>&1
echo "pictures done $(date)" >> $L
mkdir -p draw/videos; C8=out/final_T68
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $T6/video61e.py $1 $2 $3 $4 $C6/$6 $C8/$6 $5 "T66c" "T68" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string -of csv=p=0 $5)" >> $L; }
vid yard61 y61c_l_s603 140 212 draw/videos/yard_y61c_s603_bird_140_212_T66c_vs_T68.mp4 yard61
vid yard61 y61h_l_s608 728 766 draw/videos/yard_y61h_s608_animal1_728_766_T66c_vs_T68.mp4 yard61
vid sim vs59seq_tile_fast_s301 0 166 draw/videos/sim_s301_tile_fast_0_166_T66c_vs_T68.mp4 sim
chk
echo "DONE $(date)" > logs/Q2.DONE; echo "DONE $(date)" >> $L

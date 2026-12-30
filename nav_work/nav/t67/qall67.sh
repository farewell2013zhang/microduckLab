#!/bin/zsh
# t67/qall67.sh: T67 final chain (config = dev r1 = SHO=1,DH=1), no decisions inside: (1) q67f.sh final untuned T67; (2) mktab67 (T61e, T66c,
# T67); (3) probe pictures T66c | T67 (yard bird + other yard animals crops, sim s321 / s300); (4) videos original | T66c | T67 (never overwrite,
# ffmpeg decode check). Markers logs/QALL67.DONE | logs/QALL67.FAIL, log logs/qall67.log.
setopt nonomatch
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t67; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qall67.log; T6=../t66
rm -f logs/QALL67.DONE logs/QALL67.FAIL
fail() { echo "FAIL $* $(date)" > logs/QALL67.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
./q67f.sh "SHO=1,DH=1" T67 || fail final_T67
echo "final T67 done $(date)" >> $L; chk
$PY mktab67.py T67 > logs/mktab67.log 2>&1 || fail mktab
C6=$T6/out/final_T66c; C7=out/final_T67; P=draw/final_probe; mkdir -p $P
{ $PY crops.py yard61 y61c_l_s603 144-208:2 $P/yard_y61c_bird_144_208_T66c_vs_T67.jpg $C6/yard61 $C7/yard61
  for x in "y61h_l_s608:1:730-764:2" "y61a_l_s601:2:1096-1132:2" "y61b_l_s602:0:312-340:2" "y61a_l_s601:1:616-650:2" "y61h_l_s608:0:310-338:2"; do
    tg=${x%%:*}; r=${x#*:}; k=${r%%:*}; fr=${r#*:}
    K=$k $PY crops.py yard61 $tg $fr $P/yard_${tg}_a${k}_${fr%%:*}_T66c_vs_T67.jpg $C6/yard61 $C7/yard61; done
  $PY $T6/cmp65.py sim vs59rea_hall_wood_window_s321 35 130 5 $C6/sim $C7/sim $P/sim_s321_35_130_T66c_vs_T67.jpg T66c T67
  $PY $T6/cmp65.py sim vs59seq_carpet_rolling_s300 35 100 3 $C6/sim $C7/sim $P/sim_s300_35_100_T66c_vs_T67.jpg T66c T67
  $PY $T6/bgsum65.py $C7; } > logs/final_probe.log 2>&1
echo "probes done $(date)" >> $L
mkdir -p draw/videos
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $T6/video61e.py $1 $2 $3 $4 $C6/$6 $C7/$6 $5 "T66c" "T67" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string -of csv=p=0 $5)" >> $L; }
vid yard61 y61c_l_s603 140 212 draw/videos/yard_y61c_s603_bird_140_212_T66c_vs_T67.mp4 yard61
vid yard61 y61h_l_s608 728 766 draw/videos/yard_y61h_s608_animal1_728_766_T66c_vs_T67.mp4 yard61
vid sim vs59rea_hall_wood_window_s321 35 130 draw/videos/sim_s321_red_ball_35_130_T66c_vs_T67.mp4 sim
chk
echo "DONE $(date)" > logs/QALL67.DONE; echo "DONE $(date)" >> $L

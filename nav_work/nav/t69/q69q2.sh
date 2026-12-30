#!/bin/zsh
# t69/q69q2.sh: T69 queue 2 (dev iteration 2 = RQV + CRS=2), no decisions inside: (0) hold69_r2.py -> hold69.py (old kept as hold69_r1.py);
# (1) dev r0b (identity SHO=1, must equal r0) and r2 (T69 + RQV=1); (2) final T69v (q69f.sh); (3) mktab69 T68a T69 T69n T69v, bird;
# (4) pictures (bird crops, s9100, wrong re-acquisitions) for T69v; (5) videos original | T66c | T69v (never overwrite, decode check).
# Markers logs/Q2.DONE | logs/Q2.FAIL; log logs/q2.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t69; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q2.log; T6=$N/t66
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q2.DONE logs/Q2.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q2.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
[ -e hold69_r1.py ] || cp hold69.py hold69_r1.py; cp hold69_r2.py hold69.py
V69v="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRV=1,RQV=1,CRS=2"
./q69d.sh r0b "SHO=1" || fail r0b; chk
diff <(grep -v "ms/frame\|s over\|^HP" res/dev_r0.txt) <(grep -v "ms/frame\|s over\|^HP" res/dev_r0b.txt) > logs/r0b_diff.txt && echo "r0b identical to r0" >> $L || echo "r0b DIFFERS from r0" >> $L
./q69d.sh r2 "$V69v" || fail r2; chk
echo "dev done $(date)" >> $L
./q69f.sh "$V69v" T69v || fail final_T69v; chk
echo "final done $(date)" >> $L
$PY mktab69.py T68a T69 T69n T69v > logs/mktab69.log 2>&1 || echo "mktab failed" >> $L
$PY birdhit69.py res/sets/score61_yard61_T69_C12_S3+S4.json res/sets/score61_yard61_T69n_C12_S3+S4.json res/sets/score61_yard61_T69v_C12_S3+S4.json res/sets/score61_yard61_T68a_C12_S3+S4.json $N/t67/res/sets/score61_yard61_T66c_rescore.json > res/bird_final.txt 2>&1
C6=$T6/out/final_T66c; P=draw/final_probe; mkdir -p $P
{ $PY ../t67/crops.py yard61 y61c_l_s603 140-212:2 $P/yard_y61c_bird_140_212_T66c_vs_T69v.jpg $C6/yard61 out/final_T69v/yard61
  $PY $T6/cmp65.py sim vs59phg_s9100 40 110 3 $C6/sim out/final_T69v/sim $P/sim_phg_s9100_T66c_vs_T69v.jpg T66c T69v
  $PY drawrq69.py T69v; } > logs/final_probe_q2.log 2>&1
echo "pictures done $(date)" >> $L
mkdir -p draw/videos; C8=out/final_T69v
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $T6/video61e.py $1 $2 $3 $4 $C6/$6 $C8/$6 $5 "T66c" "T69v" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string -of csv=p=0 $5)" >> $L; }
vid yard61 y61c_l_s603 140 212 draw/videos/yard_y61c_s603_bird_140_212_T66c_vs_T69v.mp4 yard61
vid yard61 y61h_l_s608 728 766 draw/videos/yard_y61h_s608_animal1_728_766_T66c_vs_T69v.mp4 yard61
vid sim vs59seq_tile_fast_s301 0 166 draw/videos/sim_s301_tile_fast_0_166_T66c_vs_T69v.mp4 sim
chk
echo "DONE $(date)" > logs/Q2.DONE; echo "DONE $(date)" >> $L

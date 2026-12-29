#!/bin/zsh
# t66/qall66.sh: T66 final chain, no decisions inside. (0) dev run of the variant T66b (DROPC=1,SHC=1) for reporting; (1) final untuned
# T65s (T65 code + seeded k-means = hold66 with every T66 flag off), T66 (dev r2 = defaults), T66b; (2) mktab66; (3) before/after probe
# pictures T65 | T66; (4) floor-side spill under the balls; (5) videos original | T65 | T66 (never overwrite, ffmpeg decode check).
# Markers logs/QALL66.DONE | logs/QALL66.FAIL, log logs/qall66.log.
setopt nonomatch
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t66; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qall66.log
rm -f logs/QALL66.DONE logs/QALL66.FAIL
fail() { echo "FAIL $* $(date)" > logs/QALL66.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
./q66d.sh r2b "DROPC=1,SHC=1" > /dev/null 2>&1 || fail dev_r2b
echo "dev r2b done $(date)" >> $L
OFF="LT2=0,LANC=0,SAT=0,VSP=0,SHZ=0,SHP=0"
for x in "T65s:$OFF" "T66:" "T66b:DROPC=1,SHC=1"; do
  VN=${x%%:*}; HPX=${x#*:}; chk
  ./q66f.sh "$HPX" $VN || fail final_$VN
  echo "final $VN done $(date)" >> $L
done
$PY mktab66.py > logs/mktab66.log 2>&1 || fail mktab
# ---- before / after probe pictures (T65 | T66)
T5=../t65/out/final_T65/sim; T6=out/final_T66/sim; P=draw/final_probe; mkdir -p $P
{ $PY full66.py sim vs59seq_tile_approach_s301 76,86,96,118,125 $T5 $T6 $P/s301_tile_approach_reflection_T65_vs_T66.jpg T65 T66
  $PY full66.py sim vs59seq_tile_fast_s301 27,49,58,62,97,103 $T5 $T6 $P/s301_tile_fast_reflection_T65_vs_T66.jpg T65 T66
  $PY full66.py sim vs59seq_pulsing_light_circle_s300 88,96,104,112,120 $T5 $T6 $P/s300_pulsing_shadow_T65_vs_T66.jpg T65 T66
  $PY full66.py sim vs59seq_plain_crossing_s300 15,40,60,80,100 $T5 $T6 $P/s300_plain_crossing_reflection_T65_vs_T66.jpg T65 T66
  $PY cmp65.py sim vs59rea_hall_wood_window_s321 35 130 5 $T5 $T6 $P/s321_35_130_shadow_T65_vs_T66.jpg T65 T66
  $PY cmp65.py sim vs59rea_hall_wood_window_s321 35 130 5 out/final_T65s/sim $T6 $P/s321_35_130_shadow_T65s_vs_T66.jpg "T65s (seeded)" T66
  $PY cmp65.py sim vs59seq_carpet_rolling_s300 35 100 3 $T5 $T6 $P/s300_35_100_T65_vs_T66.jpg T65 T66
  for d in $T5 out/final_T65s/sim $T6 out/final_T66b/sim; do for k in 0 3; do
    DK=$k $PY spill66.py sim $d vs59rea_hall_wood_window_s321 35 130; DK=$k $PY spill66.py sim $d vs59seq_carpet_rolling_s300 35 100
    DK=$k $PY spill66.py sim $d vs59seq_pulsing_light_circle_s300 0 170; DK=$k $PY spill66.py sim $d vs59rea_room_wood_ball_s321 0 170; done; done
  for v in T66 T66b; do $PY bgsum65.py out/final_$v; done; } > logs/final_probe.log 2>&1
echo "probes done $(date)" >> $L
# ---- videos original | T65 | T66
mkdir -p draw/videos
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY video61e.py sim $1 $2 $3 $4 out/final_T66/sim $5 "T65" "T66" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt)" >> $L; }
vid vs59seq_tile_approach_s301 70 130 $T5 draw/videos/sim_s301_tile_approach_reflection_70_130_T65_vs_T66.mp4
vid vs59seq_pulsing_light_circle_s300 80 125 $T5 draw/videos/sim_s300_pulsing_light_circle_80_125_T65_vs_T66.mp4
vid vs59rea_hall_wood_window_s321 35 130 $T5 draw/videos/sim_s321_red_ball_shadow_35_130_T65_vs_T66.mp4
chk
echo "DONE $(date)" > logs/QALL66.DONE; echo "DONE $(date)" >> $L

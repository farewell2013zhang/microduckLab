#!/bin/zsh
# t74/qpost.sh: post steps after qfin: changed error frames original | T72 | variant (draw71), lost-hit / target frames, region graphs of the
# user add cases (draw74), outline/add check (oc74, T74a vs T72 and T74 vs T74b), proposal check (pc74, T74b and T74), videos. Marker logs/QP.DONE|FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t74; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qpost.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QP.DONE logs/QP.FAIL
fail() { echo "FAIL $* $(date)" > logs/QP.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $(date)" >> $L; T72F=$N/t72/out/final_T72
for V in T74a T74b T74; do [ -s res/changed74_list_$V.txt ] || continue
  COLS="T72=$T72F,$V=$N/t74/out/final_$V" $PY $N/t71/draw71.py res/changed74_list_$V.txt draw/changed_$V > logs/draw_changed_$V.log 2>&1 || fail drawch$V; done
: > res/targets74_list.txt
for f in $(seq 60 90); do echo "sim vs59rea_bedroom_carpet_walker_s310 $f target" >> res/targets74_list.txt; done
for f in $(seq 4836 4860); do echo "fresh59 t59d_l_s283 $f target" >> res/targets74_list.txt; done
for f in 66 67 68 69 70 71 72 73 74; do echo "sim vs59rea_boxes_tile_cardboard_s320 $f lost-hit" >> res/targets74_list.txt; done
for f in 85 86 87 88; do echo "sim vs59phg_s9106 $f lost-hit" >> res/targets74_list.txt; done
for f in 1134 1137; do echo "fresh59 t59d_l_s283 $f lost-hit" >> res/targets74_list.txt; done
for f in 3100 3316 3317; do echo "fresh59 t59c_l_s282 $f lost-hit" >> res/targets74_list.txt; done
echo "sim vs59hld_walker_on_tile_s303 95 user-add" >> res/targets74_list.txt
for f in 164 165; do echo "sim vs59rea_boxes_tile_cardboard_s310 $f user-add" >> res/targets74_list.txt; done
for f in 78 79; do echo "sim vs59hld_camo_wood_s304 $f user-add" >> res/targets74_list.txt; done
COLS="T72=$T72F,T74a=$N/t74/out/final_T74a,T74b=$N/t74/out/final_T74b,T74=$N/t74/out/final_T74" $PY $N/t71/draw71.py res/targets74_list.txt draw/targets >> $L 2>&1 || fail drawtg
for k in sim1 sim2; do T72D=$T72F/sim $PY draw74.py sim out/final_T74a/dbg_$k.pkl draw/must74/sim vs59hld_walker_on_tile_s303:93-97 vs59rea_boxes_tile_cardboard_s310:162-166 vs59hld_camo_wood_s304:76-80 >> $L 2>&1; done
for k in sim1 sim2; do $PY drawp74.py sim out/pf/dbg_$k.pkl draw/propgraph/sim >> $L 2>&1; done
$PY drawp74.py fresh59 out/pf/dbg_fresh59.pkl draw/propgraph/fresh59 >> $L 2>&1
echo "draw done $(date)" >> $L
TAGV=T74a BASED=$T72F $PY oc74.py out/final_T74a 8 > logs/oc_T74a.log 2>&1 || fail ocA
TAGV=T74 BASED=$N/t74/out/final_T74b $PY oc74.py out/final_T74 8 > logs/oc_T74.log 2>&1 || fail ocAB
TAGV=T74b $PY pc74.py out/final_T74b 8 > logs/pc_T74b.log 2>&1 || fail pcB
TAGV=T74 $PY pc74.py out/final_T74 8 > logs/pc_T74.log 2>&1 || fail pcAB
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $T72F/$1 out/final_T74/$1 $5 "T72" "T74" >> $L 2>&1 || return 1
  ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
mkdir -p draw/videos
vid sim vs59rea_bedroom_carpet_walker_s310 50 100 draw/videos/bedroom_carpet_walker_s310_50_100_T72_vs_T74.mp4 || fail vid1
vid fresh59 t59d_l_s283 4830 4870 draw/videos/twin_s283_4830_4870_T72_vs_T74.mp4 || fail vid2
echo "DONE $(date)" > logs/QP.DONE; echo "DONE $(date)" >> $L

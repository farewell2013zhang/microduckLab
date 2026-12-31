#!/bin/zsh
# t75/qpost75.sh: after qfin75: changed error frames original | T72 | T75 (draw71), target / lost-hit frames, proposal check (pc75, false kinds),
# prop75 region graphs of WATCH windows (drawp75), region-hypothesis images (reghyp75), videos. Marker logs/QP.DONE|FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t75; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qpost.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QP.DONE logs/QP.FAIL
fail() { echo "FAIL $* $(date)" > logs/QP.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $(date)" >> $L; T72F=$N/t72/out/final_T72
[ -s res/changed75_list_T75.txt ] && { COLS="T72=$T72F,T75=$N/t75/out/final_T75" $PY $N/t71/draw71.py res/changed75_list_T75.txt draw > logs/draw_changed.log 2>&1 || fail drawch; }
: > res/targets75_list.txt
for f in $(seq 60 90); do echo "sim vs59rea_bedroom_carpet_walker_s310 $f target" >> res/targets75_list.txt; done
for f in $(seq 4836 4860); do echo "fresh59 t59d_l_s283 $f target" >> res/targets75_list.txt; done
for f in $(seq 20 60); do echo "sim vs59phg_s9100 $f target" >> res/targets75_list.txt; done
for f in 66 67 68 69 70 71 72 73 74; do echo "sim vs59rea_boxes_tile_cardboard_s320 $f lost-hit" >> res/targets75_list.txt; done
for f in 85 86 87 88; do echo "sim vs59phg_s9106 $f lost-hit" >> res/targets75_list.txt; done
for f in 1134 1137; do echo "fresh59 t59d_l_s283 $f lost-hit" >> res/targets75_list.txt; done
echo "fresh59 t59c_l_s282 3100 lost-hit" >> res/targets75_list.txt
COLS="T72=$T72F,T75=$N/t75/out/final_T75" $PY $N/t71/draw71.py res/targets75_list.txt draw/targets >> $L 2>&1 || fail drawtg
for k in sim1 sim2; do $PY drawp75.py sim out/pf/dbg_$k.pkl draw/propgraph/sim >> $L 2>&1; done
$PY drawp75.py fresh59 out/pf/dbg_fresh59.pkl draw/propgraph/fresh59 >> $L 2>&1
$PY reghyp75.py draw/regions >> $L 2>&1 || fail reghyp
echo "draw done $(date)" >> $L
TAGV=T75 $PY pc75.py out/final_T75 6 > logs/pc_T75.log 2>&1 || fail pc
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $T72F/$1 out/final_T75/$1 $5 "T72" "T75" >> $L 2>&1 || return 1
  ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
mkdir -p draw/videos
vid sim vs59rea_bedroom_carpet_walker_s310 50 100 draw/videos/bedroom_carpet_walker_s310_50_100_T72_vs_T75.mp4 || fail vid1
vid fresh59 t59d_l_s283 4830 4870 draw/videos/twin_s283_4830_4870_T72_vs_T75.mp4 || fail vid2
echo "DONE $(date)" > logs/QP.DONE; echo "DONE $(date)" >> $L

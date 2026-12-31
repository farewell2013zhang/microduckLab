#!/bin/zsh
# t73/qpost.sh VN: after the chosen final out/final_VN: must-check region-graph drawings (draw/must), original | T72 | T73 for changed
# error frames (draw/<set>) and T72 lost-hit frames (draw/lost), outline check (oc73.py), bedroom truth-area check, videos. Marker logs/QP.DONE|FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t73; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; VN=$1; F=out/final_$VN; L=logs/qpost.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QP.DONE logs/QP.FAIL
fail() { echo "FAIL $* $(date)" > logs/QP.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $(date) $VN" >> $L; df -h / | tail -1 >> $L
MS="vs59phg_s9100:38-42 vs59rea_boxes_tile_cardboard_s310:161-165 vs59phg_s9106:113-117 vs59hld_camo_wood_s304:65-69 vs59seq_walker_on_wood_s300:142-146 vs59rea_bedroom_carpet_walker_s310:60-90 vs59rea_boxes_tile_cardboard_s320:66-74 vs59phg_s9106:85-88"
for k in sim1 sim2; do T72D=$N/t72/out/final_T72/sim $PY draw73.py sim $F/dbg_$k.pkl draw/must/sim ${=MS} >> $L 2>&1 || fail must$k; done
T72D=$N/t72/out/final_T72/fresh59 $PY draw73.py fresh59 $F/dbg_fresh59.pkl draw/must/fresh59 t59c_l_s282:3490-3540 t59c_l_s282:3100-3100 t59c_l_s282:3316-3317 t59d_l_s283:1134-1134 t59d_l_s283:1137-1137 t59d_l_s283:4847-4847 >> $L 2>&1 || fail mustfr
# T72 lost-hit frames + must-check frames: original | T72 | T73
: > res/lost73_list.txt
for f in 66 67 68 69 70 71 72 73 74; do echo "sim vs59rea_boxes_tile_cardboard_s320 $f lost-hit" >> res/lost73_list.txt; done
for f in 85 86 87 88; do echo "sim vs59phg_s9106 $f lost-hit" >> res/lost73_list.txt; done
for f in 1134 1137 4847; do echo "fresh59 t59d_l_s283 $f lost-hit" >> res/lost73_list.txt; done
for f in 3100 3316 3317; do echo "fresh59 t59c_l_s282 $f lost-hit" >> res/lost73_list.txt; done
for f in 40; do echo "sim vs59phg_s9100 $f must" >> res/lost73_list.txt; done
echo "sim vs59rea_boxes_tile_cardboard_s310 163 must" >> res/lost73_list.txt; echo "sim vs59phg_s9106 115 must" >> res/lost73_list.txt
echo "sim vs59hld_camo_wood_s304 67 must" >> res/lost73_list.txt; echo "sim vs59seq_walker_on_wood_s300 144 must" >> res/lost73_list.txt
for f in 60 65 70 75 80 85 90; do echo "sim vs59rea_bedroom_carpet_walker_s310 $f must" >> res/lost73_list.txt; done
for f in 3500 3520 3536; do echo "fresh59 t59c_l_s282 $f must" >> res/lost73_list.txt; done
COLS="T72=$N/t72/out/final_T72,T73=$N/t73/$F" $PY $N/t71/draw71.py res/lost73_list.txt draw/lost >> $L 2>&1 || fail drawlost
COLS="T72=$N/t72/out/final_T72,T73=$N/t73/$F" $PY $N/t71/draw71.py res/changed73_list_$VN.txt draw > logs/draw_changed.log 2>&1 || fail drawch
echo "draw done $(date)" >> $L
$PY oc73.py $F 4 > logs/oc73.log 2>&1 || fail oc
# bedroom: does the dark blue box loom? truth area + bbox per frame 50-100
$PY - > res/bedroom_truth_area.txt 2>>$L <<'E' || fail bedroom
import sys; N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t66'); import common61b as C
sys.path.insert(0, f'{N}/t59'); import sc59, truth59 as TR, lk51 as LK, numpy as np, cv2
tag = 'vs59rea_bedroom_carpet_walker_s310'; cl = C.clip_of('sim', tag); S = TR.seg(tag)
for f in range(50, 101):
    t = LK.truth_half(S, cl.Z, f, C.R4); n, lab, st, cen = cv2.connectedComponentsWithStats(t.astype(np.uint8), 8)
    comps = sorted([(int(st[i, 4]), int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])) for i in range(1, n)], reverse=True)[:3]
    print(f, 'area', int(t.sum()), 'components (area,x,y,w,h)', comps)
E
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $N/t72/out/final_T72/$1 $F/$1 $5 "T72" "T73" >> $L 2>&1 || return 1
  ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
mkdir -p draw/videos
vid sim vs59phg_s9100 20 60 draw/videos/s9100_20_60_T72_vs_T73.mp4 || fail vid1
vid sim vs59rea_bedroom_carpet_walker_s310 50 100 draw/videos/bedroom_carpet_walker_s310_50_100_T72_vs_T73.mp4 || fail vid2
df -h / | tail -1 >> $L; echo "DONE $(date)" > logs/QP.DONE; echo "DONE $(date)" >> $L

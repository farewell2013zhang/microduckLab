#!/bin/zsh
# t75/qdiag.sh NAME "PP": prop75 on the diagnosis windows (targets + T74b false samples + lost-hit frames), WATCH on all; drawings tmp/dg_NAME
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t75; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; I=$N/t61e/out/final
export OMP_NUM_THREADS=1 PP=$2; O=tmp/dg_$1; rm -rf $O; mkdir -p $O
run() { local st=$1 tag=$2 a=$3 b=$4 sub=$5
  FRAMES=$a-$b WATCH="$tag:$a-$b" IN=$I/$st/main1/C12_S3+S4 OUT=$O/out_$sub PLOG=$O/p.jsonl CANDLOG=$O/c_$sub.jsonl DBG75=$O/d_$sub.pkl $PY prop75.py $st $tag >> $O/log.txt 2>&1
  $PY drawp75.py $st $O/d_$sub.pkl $O/draw/$sub >> $O/log.txt 2>&1; rm -rf $O/out_$sub; }
( run sim vs59rea_bedroom_carpet_walker_s310 60 90 bed; run sim vs59phg_s9100 20 60 s9100; run fresh59 t59d_l_s283 4834 4862 cyl; run sim vs59rea_boxes_tile_cardboard_s320 63 77 s320; run sim vs59phg_s9106 82 91 s9106
  run sim vs59hld_cylinder_tile_pulsing_s303 125 137 f_cyltile; run sim vs59hld_stop_and_go_wood_s303 117 129 f_stopgo ) &
( run fresh59 t59c_l_s282 1546 1558 f_s282; run fresh59 t59d_l_s283 3399 3411 f_s283curt; run sim vs59seq_plain_crossing_s300 60 72 f_plain; run sim vs59seq_pulsing_light_wood_s300 95 107 f_pulse
  run yard61 y61f_l_s606 1475 1487 f_y606; run yard61 y61h_l_s608 558 570 f_y608; run fresh59 t59d_l_s283 1131 1140 s283lh; run fresh59 t59c_l_s282 3096 3104 s282lh ) &
wait; echo DONE > $O/DONE

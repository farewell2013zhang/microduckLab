#!/bin/zsh
# t80/q80.sh: ONE queue (stage 2+3 dev): det80 on the 4 dev families (2 processes), dev scoring (q80dsc.sh, same as T78 dev scoring),
# stage-1 drawings of WATCH ranges. Marker logs/Q80.DONE / logs/Q80.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t80; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=${R:-n80}; L=logs/q80_$R.log; rm -f logs/Q80.DONE logs/Q80.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q80.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
avail=$(df -g / | tail -1 | awk '{print $4}'); echo "start $(date) free ${avail}G" >> $L; [ $avail -ge 8 ] || fail disk
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; O=out/dev/$R
SD="vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321"
W='vs59rea_room_wood_ball_s310:90-130;vs59rea_boxes_tile_cardboard_s321:55-80;t59a_l_s280:2450-2480;t59b_l_s281:8500-8530;t42v_l_s233:2300-2340'
run() { # st key IN tags...
  local st=$1 k=$2 in=$3; shift 3
  [ -e $O/$k/DONE ] && return 0
  rm -rf $O/$k; mkdir -p $O/$k
  IN=$in OUT=$O/$k WATCH=$W DBG80=$O/dbg $PY det80.py $st $* >> logs/det_${R}_$k.log 2>&1 || return 1
  touch $O/$k/DONE
}
( run sim simdev $SM ${=SD} && run dY dY $B/dY/main1/C12_S3+S4 y60c_l_s603 y60f_l_s606 && run fresh59 twa $B/tw/main1/C12_S3+S4 t59a_l_s280 ) & a=$!
( run dP dP $B/dP/main1/C12_S3+S4 t42v_l_s217 t42v_l_s233 && run fresh59 twb $B/tw/main1/C12_S3+S4 t59b_l_s281 ) & b=$!
wait $a || fail detA; wait $b || fail detB
mkdir -p $O/tw; cp $O/twa/*.pkl $O/twb/*.pkl $O/tw/; cat $O/twa/det80.jsonl $O/twb/det80.jsonl > $O/tw/det80.jsonl
echo "det done $(date)" >> $L
./q80dsc.sh $R $O >> $L 2>&1; [ -e logs/Q73D_$R.DONE ] || fail dsc
for p in $O/dbg/*.pkl; do
  f=${p:t:r}; tag=${f%_*_*}
  case $tag in vs59*) st=sim;; t59*) st=fresh59;; t42v*) st=dP;; *) st=dY;; esac
  $PY draw80.py $st $tag $p draw/st1_$R/$tag $O/${${(M)tag:#vs59*}:+simdev}${${(M)tag:#t59*}:+tw}${${(M)tag:#t42v*}:+dP} >> $L 2>&1 || fail draw
done
echo "DONE $(date)" > logs/Q80.DONE; echo "DONE $(date)" >> $L

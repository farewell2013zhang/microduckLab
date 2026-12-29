#!/bin/zsh
# t53d/qall.sh: T53b FROZEN (dev 1) -> probe round p2 -> full eval tune (s217+s218) -> seen held s233 -> probe videos (H.264 checked).
# 1 heavy worker (recording agent holds the other slot). Marker logs/QALL.DONE | logs/QALL.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53d; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QALL.DONE logs/QALL.FAIL; fail() { echo "FAIL at $1 $(date)" > logs/QALL.FAIL; exit 1; }
./qp.sh p2 || fail qp
./evalset.sh tune 1 T53b t42v_l_s217 t42v_l_s218 || fail tune; [ -f logs/SET_tune.DONE ] || fail tune
./evalset.sh seen233 1 T53b t42v_l_s233 || fail seen; [ -f logs/SET_seen233.DONE ] || fail seen
for v in "p2_rug t42v_l_s233 2340 2375 spin_exit" "p2_l233 t42v_l_s233 9620 9650 after_leave" "p2_c1 t42v_l_s218 2612 2678 userclip_t170"; do
  set -- ${=v}; $PY vid53.py $1 $2 $3 $4 $5 >> logs/vid.log 2>&1 || fail vid$5
  f=draw/vid53_$5.mp4; c=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name -of csv=p=0 $f)
  e=$(ffmpeg -v error -i $f -f null - 2>&1 | wc -l | tr -d ' '); echo "$f codec $c decode_errors $e" >> logs/vid.log
  [ "$c" = h264 ] && [ "$e" = 0 ] || fail vidcheck$5
done
echo "DONE $(date)" > logs/QALL.DONE

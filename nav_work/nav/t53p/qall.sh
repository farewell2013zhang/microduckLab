#!/bin/zsh
# t53p/qall.sh: FROZEN T53p full eval (2 heavy workers): tune -> seen233 -> clean54 (+ subsets normal/STILL/PEER) -> cmp table -> video check.
# Markers logs/QALL.DONE | logs/QALL.FAIL (trap on any unexpected exit; watchdog: no new output in logs/ or out/sets/ for 30 min -> FAIL).
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t53p; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QALL.DONE logs/QALL.FAIL; L=logs/qall.log; : > $L
fail() { [ -f logs/QALL.FAIL ] || echo "FAIL $* $(date)" > logs/QALL.FAIL; kill $WD 2>/dev/null; pkill -P $$ 2>/dev/null; exit 1; }
trap '[ -f logs/QALL.DONE ] || { [ -f logs/QALL.FAIL ] || echo "FAIL trap (unexpected exit) $(date)" > logs/QALL.FAIL; }; kill $WD 2>/dev/null' EXIT
trap 'fail signal' INT TERM HUP
ME=$$
( while kill -0 $ME 2>/dev/null; do sleep 120
    new=$(find logs out/sets dev -type f -mmin -30 2>/dev/null | head -1)
    if [ -z "$new" ]; then echo "FAIL watchdog: no new output 30 min $(date)" > logs/QALL.FAIL; pkill -f "evalrun.py T53p"; kill -TERM $ME; exit; fi
  done ) & WD=$!
st() { echo "$(date '+%F %T') $*" >> $L; df -h / | tail -1 >> $L; }
cmp -s con53.py con53_frozen.py && cmp -s seg53.py seg53_frozen.py && cmp -s eval53.py eval53_frozen.py || fail "code differs from frozen"
st start
st "stage 1 tune"; ./evalset.sh tune 2 T53p t42v_l_s217 t42v_l_s218 || fail tune
st "stage 2 seen233"; ./evalset.sh seen233 2 T53p t42v_l_s233 || fail seen233
CT=(t54a_l_s270 t54b_l_s271 t54c_l_s272 t54d_l_s275 t54e_l_s276)
st "stage 3 clean54"; ./evalset.sh clean54 2 T53p $CT || fail clean54
st "stage 4 subsets"
for sub in "clean54n t54a_l_s270 t54b_l_s271 t54c_l_s272" "clean54s t54d_l_s275" "clean54p t54e_l_s276"; do
  a=(${=sub}); nm=$a[1]; tg=($a[2,-1]); mkdir -p out/sets/$nm/T53p
  for t in $tg; do for f in out/sets/clean54/T53p/${t}_*.pkl; do ln -sf $D/$f out/sets/$nm/T53p/${f:t}; done; done
  nice -n 19 $PY postset.py $nm T53p $tg > logs/set_${nm}_T53p_post.log 2>&1 || fail "post $nm"
done
st "stage 5 cmp"; $PY cmp53p.py > logs/cmp.out 2>&1 || fail cmp
st "stage 6 video check"; : > logs/video_check.txt
for v in draw/sets/*T53p*/*.mp4; do [ -f $v ] || continue
  c=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string -of csv=p=0 $v)
  e=$(ffmpeg -v error -i $v -f null - 2>&1 | wc -l | tr -d ' ')
  echo "$v $c decode_errors=$e" >> logs/video_check.txt
  [[ $c == h264,avc1 && $e == 0 ]] || fail "video $v $c $e"
done
st done; echo "DONE $(date)" > logs/QALL.DONE; kill $WD 2>/dev/null; exit 0

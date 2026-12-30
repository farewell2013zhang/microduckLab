#!/bin/zsh
# t70/q70a.sh: item 4 false_all for T66c and T69 on the final sets (dsc70 / score70 ALLF=1), T69 extra false frames drawn into
# draw/false_all_T69/; sanity: dsc70 without ALLF on sim held T69 = t69 dsc newc. Marker logs/FALSEALL.DONE | logs/QA.FAIL; log logs/qa.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t70; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qa.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/FALSEALL.DONE logs/QA.FAIL; fail() { echo "FAIL $* $(date)" > logs/QA.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; echo "start $(date)" >> $L
TW=(t59c_l_s282 t59d_l_s283); SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); mkdir -p res/fa res/sets
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
run() { VN=$1; F=$2; DX=$3
  ALLF=1 DRAWX=$DX VNAME=$VN $PY dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY score70.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; }
( run T66c $N/t66/out/final_T66c "" ) & a=$!
( run T69 $N/t69/out/final_T69 draw/false_all_T69 ) & b=$!
wait $a || fail T66c; wait $b || fail T69
T=(${=DOMT[held]}); $PY dsc70.py t59 $REFN/sim/NEW $N/t69/out/final_T69/sim $T > res/fa/chk_sim_held_T69.json 2>>logs/dsc.err
$PY -c "
import json; a=json.load(open('res/fa/chk_sim_held_T69.json'))['newc']; b=json.load(open('$N/t69/res/sets/dsc_sim_held_T69_C12_S3+S4.json'))['newc']
print('sanity windowed dsc70 == t69 dsc (sim held T69):', {k: a[k] for k in ('false','spill_major','hit')} == {k: b[k] for k in ('false','spill_major','hit')}, a['false'], b['false'])" >> $L
$PY falseall70.py T66c T69 >> $L 2>&1 || fail summary
echo "DONE $(date)" > logs/FALSEALL.DONE; echo "DONE $(date)" >> $L

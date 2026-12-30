#!/bin/zsh
# t70/q70c.sh: false2 / spill2 (exclusive, user rule 2026-12-26) windowed + over all chunk frames for T61e T62 T63 T65 T66c T69 T70 T70c T70s
# (dsc70b / score70b ALLF=1; draws T69 / T70 extra false frames again, same names), falseall70, mktab70. Markers logs/QC.DONE | logs/QC.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t70; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qc.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QC.DONE logs/QC.FAIL; fail() { echo "FAIL $* $(date)" > logs/QC.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; echo "start $(date)" >> $L
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
run() { VN=$1; F=$2; DX=$3; SB=$4
  ALLF=1 DRAWX=$DX VNAME=$VN $PY dsc70b.py t59 $REFN/fresh59/NEW $F/fresh59$SB $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY dsc70b.py t59 $REFN/sim/NEW $F/sim$SB $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61$SB $PY score70b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; }
S=/main1/C12_S3+S4
( run T61e $N/t61e/out/final "" $S && run T62 $N/t62/out/final "" $S && run T63 $N/t63/out/final "" $S && run T65 $N/t65/out/final_T65 "" "" && run T66c $N/t66/out/final_T66c "" "" ) & a=$!
( run T69 $N/t69/out/final_T69 draw/false_all_T69 "" && run T70 out/final_T70 draw/false_all_T70 "" && run T70c out/final_T70c "" "" && run T70s out/final_T70s "" "" ) & b=$!
wait $a || fail A; wait $b || fail B
$PY falseall70.py T61e T62 T63 T65 T66c T69 T70 T70c T70s >> $L 2>&1 || fail falseall
$PY mktab70.py T66c T69 T70 T70c T70s > logs/mktab70.log 2>&1 || fail mktab
echo "DONE $(date)" > logs/QC.DONE; echo "DONE $(date)" >> $L

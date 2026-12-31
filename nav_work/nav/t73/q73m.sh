#!/bin/zsh
# t73/q73m.sh R RPX: (1) dev round R: rco73 (RP=RPX) on out/dev/ns -> out/dev/R, dev scoring of ns / t72 / R (res/dev_*.txt);
# (2) final (untuned): rco73 on out/final_T72ns -> out/final_T73R, scoring T72ns + T73R (q73sc), false_all, ALLF, mktab73 T72 T72ns T73R,
# bird. Waits for QB.DONE first. Markers logs/QM_R.DONE / QM_R.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t73; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; R=$1; L=logs/qm_$R.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QM_$R.DONE logs/QM_$R.FAIL
fail() { echo "FAIL $* $(date)" > logs/QM_$R.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && fail "disk < 8 GB"; df -h / | tail -1 >> $L; }
while [ ! -e logs/QB.DONE ]; do [ -e logs/QB.FAIL ] && fail base; sleep 30; done
echo "start $(date) RP=$2" >> $L; chk; export RP=$2
SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); I=out/dev/ns; O=out/dev/$R; rm -rf $O; mkdir -p $O
( IN=$I/tw OUT=$O/tw RLOG=$O/r_tw.jsonl DBG73=$O/dbg_tw.pkl $PY rco73.py fresh59 t59a_l_s280 t59b_l_s281 >> $L 2>&1 &&
  IN=$I/dP OUT=$O/dP RLOG=$O/r_dP.jsonl DBG73=$O/dbg_dP.pkl $PY rco73.py dP t42v_l_s217 t42v_l_s233 >> $L 2>&1 ) & a=$!
( IN=$I/dY OUT=$O/dY RLOG=$O/r_dY.jsonl DBG73=$O/dbg_dY.pkl $PY rco73.py dY y60c_l_s603 y60f_l_s606 >> $L 2>&1 &&
  IN=$I/simdev OUT=$O/simdev RLOG=$O/r_simdev.jsonl DBG73=$O/dbg_simdev.pkl $PY rco73.py sim $SD >> $L 2>&1 ) & b=$!
wait $a || fail devA; wait $b || fail devB
for V in ns t72; do [ -e res/dev_$V.txt ] || { ./q73dsc.sh $V out/dev/$V || fail dsc$V; }; done
./q73dsc.sh $R $O || fail dsc$R
echo "dev done $(date)" >> $L; chk
TW=(t59c_l_s282 t59d_l_s283); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
SIM=($(cat $N/t59/logs/simtags.txt)); H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); I=out/final_T72ns; VN=T73$R; F=out/final_$VN; rm -rf $F; mkdir -p $F
W="vs59phg_s9100:20-60;vs59phg_s9106:80-120;vs59hld_camo_wood_s304:60-70;vs59seq_walker_on_wood_s300:140-148;vs59rea_boxes_tile_cardboard_s310:158-168;vs59rea_boxes_tile_cardboard_s320:60-76;vs59rea_bedroom_carpet_walker_s310:50-100;t59c_l_s282:3490-3540;t59c_l_s282:3095-3105;t59c_l_s282:3310-3320;t59d_l_s283:1130-1140;t59d_l_s283:4840-4850"
export WATCH=$W
( IN=$I/fresh59 OUT=$F/fresh59 RLOG=$F/r_fresh59.jsonl DBG73=$F/dbg_fresh59.pkl $PY rco73.py fresh59 $TW >> $L 2>&1 &&
  IN=$I/sim OUT=$F/sim RLOG=$F/r_sim1.jsonl DBG73=$F/dbg_sim1.pkl $PY rco73.py sim $H1 >> $L 2>&1 &&
  IN=$I/dP OUT=$F/dP RLOG=$F/r_dP.jsonl DBG73=$F/dbg_dP.pkl $PY rco73.py dP t42v_l_s233 >> $L 2>&1 ) & a=$!
( IN=$I/sim OUT=$F/sim RLOG=$F/r_sim2.jsonl DBG73=$F/dbg_sim2.pkl $PY rco73.py sim $H2 >> $L 2>&1 &&
  IN=$I/yard61 OUT=$F/yard61 RLOG=$F/r_yard61.jsonl DBG73=$F/dbg_yard61.pkl $PY rco73.py yard61 $Y >> $L 2>&1 ) & b=$!
wait $a || fail rcoA; wait $b || fail rcoB
echo "final rco done $(date)" >> $L; chk
[ -e logs/Q73SC_T72ns.DONE ] || { ./q73sc.sh T72ns out/final_T72ns || fail scns; }
./q73sc.sh $VN $F || fail sc$VN
REFN=$N/t59/out/sets; typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321); T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
fa() { local VN=$1 F=$2 DX=draw/false_all_$1; rm -rf $DX
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70b.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || return 1; done
  ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY score73b.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || return 1; }
allf() { local VN=$1 F=$2
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
if [ ! -e res/allf/frj_sim_photo_gen_T72ns.json ]; then ( fa T72ns out/final_T72ns ) & a=$!; ( allf T72ns out/final_T72ns ) & b=$!; wait $a || fail faNS; wait $b || fail allfNS; fi
( fa $VN $F ) & a=$!; ( allf $VN $F ) & b=$!; wait $a || fail fa$VN; wait $b || fail allf$VN
$PY falseall73.py T72 T72ns $VN >> $L 2>&1 || fail falseall
$PY mktab73.py T72 T72ns $VN > logs/mktab73_$VN.log 2>&1 || fail mktab
cp res/t73_main_table.md res/t73_main_table_$VN.md; cp res/changed73_list.txt res/changed73_list_$VN.txt; cp res/changed73.json res/changed73_$VN.json
$PY $N/t69/birdhit69.py res/sets/score61_yard61_T72_C12_S3+S4.json res/sets/score61_yard61_T72ns_C12_S3+S4.json res/sets/score61_yard61_${VN}_C12_S3+S4.json > res/bird_$VN.txt 2>&1
chk; echo "DONE $(date)" > logs/QM_$R.DONE; echo "DONE $(date)" >> $L

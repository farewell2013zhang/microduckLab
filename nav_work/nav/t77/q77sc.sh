#!/bin/zsh
# t75/q74sc.sh VN F (env HSRC = dir holding the hold time_* files / hold logs if not F, OSRC = oos72 output, PSRC = prop74 output): scoring of a finished final output dir F (= t72/q72fb.sh parts B + C, everything written into t73). For a T73 dir
# (rco73 time73_*.txt present) the ms/frame line = hold (out/final_T72ns time_*) + rco73.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t77; cd $D; T6=$N/t66; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
VN=$1; F=$2; [ -z "$F" ] && exit 2
L=logs/q75sc_$VN.log; rm -f logs/Q75SC_$VN.DONE logs/Q75SC_$VN.FAIL
fail() { echo "FAIL $* $(date)" >> logs/Q75SC_$VN.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $(date)" >> $L
TW=(t59c_l_s282 t59d_l_s283)
SIM=($(cat $N/t59/logs/simtags.txt))
Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
# ---- B scoring
REFN=$N/t59/out/sets; mkdir -p res/sets
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
V=${VN}_C12_S3+S4; TWD=$F/fresh59; SM=$F/sim; YD=$F/yard61
( FRJ=res/sets/frj_fresh59_cd_$V.json DRAWALL=1 DRAW=draw/fresh59cd_$V VNAME=$V $PY $T6/dsc61e.py t59 $REFN/fresh59/NEW $TWD $TW > res/sets/dsc_fresh59_cd_$V.json 2>>logs/dsc.err || exit 1
  for dom in seq held; do T=(${=DOMT[$dom]})
    FRJ=res/sets/frj_sim_${dom}_$V.json DRAWALL=1 DRAW=draw/sim_${dom}_$V VNAME=$V $PY $T6/dsc61e.py t59 $REFN/sim/NEW $SM $T > res/sets/dsc_sim_${dom}_$V.json 2>>logs/dsc.err || exit 1; done
  OUTD=$YD DRAW=1 $PY $N/t77/score76.py yard61 $V $Y > logs/score_yard61_$V.log 2>&1 || exit 1 ) & d1=$!
( for dom in real photo_old photo_gen; do T=(${=DOMT[$dom]})
    FRJ=res/sets/frj_sim_${dom}_$V.json DRAWALL=1 DRAW=draw/sim_${dom}_$V VNAME=$V $PY $T6/dsc61e.py t59 $REFN/sim/NEW $SM $T > res/sets/dsc_sim_${dom}_$V.json 2>>logs/dsc.err || exit 1; done
  T=(${=DOMT[real]}); T2=(${T:|DEV2})
  FRJ=res/sets/frj_sim_realnodev_$V.json VNAME=$V $PY $T6/dsc61e.py t59 $REFN/sim/NEW $SM $T2 > res/sets/dsc_sim_realnodev_$V.json 2>>logs/dsc.err || exit 1
  LIST=res/sets/list_dP_$V.txt $PY $T6/dsc61e.py twin $T61/out/ref/probe58 $F/dP t42v_l_s233 > res/sets/dscdev_dP_$V.json 2>>logs/dsc.err || exit 1 ) & d2=$!
wait $d1 || fail D1; wait $d2 || fail D2
echo "B scoring done $(date)" >> $L
T2=(${SIM:|DEV2})
WL=res/hc_wrong_${VN}_twin.json $PY $T6/heldchk64.py t59 fresh59 $TWD $TW > res/hc_final_${VN}_twin.json 2>>logs/dsc.err || fail hc
WL=res/hc_wrong_${VN}_sim.json $PY $T6/heldchk64.py t59 sim $SM $T2 > res/hc_final_${VN}_sim.json 2>>logs/dsc.err || fail hc
WL=res/hc_wrong_${VN}_yard.json $PY $T6/heldchk64.py yard yard61 $YD $Y > res/hc_final_${VN}_yard.json 2>>logs/dsc.err || fail hc
# ---- C checks + tables
awk '$1=="t42v_l_s233" && $2>=2280 && $2<=2380' res/sets/list_dP_$V.txt > res/s233_check_$VN.txt
echo "s233 2280-2380 lines ($V): $(wc -l < res/s233_check_$VN.txt), false/spill: $(grep -c 'new=[a-z+_]*\(false\|spill\)' res/s233_check_$VN.txt)" >> $L
HF=${HSRC:-$F}
cat $HF/*/time_*.txt | awk '{t+=$1; n+=$2} END {printf "%.1f %d\n", t, n}' > $L.ht; RT=$(cat $F/*/time77p_*.txt 2>/dev/null | awk '{t+=$1} END {printf "%.1f", t+0}')
read HT HN < $L.ht; echo "hold+rco74 $HT + $RT s over $HN frames = $(echo "scale=2; 1000*($HT+$RT)/$HN" | bc) ms/frame (rco74 $(echo "scale=2; 1000*$RT/$HN" | bc) ms/frame)" > res/runtime_$VN.txt
OT=$(find ${OSRC:-$N/t72/out/det72}/ -name 'time72_*.txt' -exec cat {} + | awk '{t+=$1} END {printf "%.1f", t+0}'); PT=0
[ -n "$PSRC" ] && PT=$(find $PSRC -name 'time75_*.txt' -exec cat {} + | awk '{t+=$1} END {printf "%.1f", t+0}')
echo "$VN hold $HT rco74 $RT oos72 $OT prop74 $PT s over $HN frames; total $(echo "scale=2; 1000*($HT+$RT+$OT+$PT)/$HN" | bc) ms/frame" > res/runtime2_$VN.txt
cat $HF/hold_*.jsonl | $PY -c "
import sys, json, collections; c=collections.Counter(); n=collections.Counter()
for l in sys.stdin:
    d=json.loads(l); w=d['why'].split(' ')[0]; c[w]+=1; n[w]+=d['n']
print('hold ends', dict(c), 'held frames by end', dict(n))" >> res/runtime_$VN.txt
cat $HF/*/time_*.txt | awk '{n+=$2; m+=$6; s+=$7; b+=$8; a+=$9; c+=$10; l+=$11; t+=$12; v+=$13; q+=$14; h+=$15} END {printf "steps ms/frame: move %.2f, light(T65 ST) %.2f, bg(held) %.2f, anchor %.2f, bg(confirmed) %.2f | T66 gain-light %.2f, satellite %.2f, virtual-static %.2f, light-anchor %.2f, shadow-on-confirmed %.2f\n", 1000*m/n, 1000*s/n, 1000*b/n, 1000*a/n, 1000*c/n, 1000*l/n, 1000*t/n, 1000*v/n, 1000*q/n, 1000*h/n}' >> res/runtime_$VN.txt
$PY $T6/bgsum65.py $HF >> res/runtime_$VN.txt
cat $HF/*/time_*.txt | awk '{n+=$2; d+=$16; f+=$17; w+=$18; u+=$19} END {printf "T67 steps ms/frame: deform step %.2f (incl. flow %.2f), scale test %.2f, update %.2f\n", 1000*d/n, 1000*f/n, 1000*w/n, 1000*u/n}' >> res/runtime_$VN.txt
$PY $N/t69/rqsum69.py $F/fresh59 $F/sim $F/yard61 $F/dP >> res/runtime_$VN.txt
cat $HF/*/time_*.txt | awk '{n+=$2; g+=$20; r+=$21; c+=$22; q+=$23} END {printf "T68 steps ms/frame: DG checks %.3f, RQ dormant search %.2f (incl. candidate checks %.2f), whole RQ chain incl. re-acquired holds %.2f\n", 1000*g/n, 1000*r/n, 1000*c/n, 1000*q/n}' >> res/runtime_$VN.txt
WL=res/rqwrong_${VN}_twin.json $PY $N/t69/rqchk69.py t59 fresh59 $TWD $TW > res/rq_final_${VN}_twin.json 2>>logs/dsc.err || fail rq
WL=res/rqwrong_${VN}_sim.json $PY $N/t69/rqchk69.py t59 sim $SM $T2 > res/rq_final_${VN}_sim.json 2>>logs/dsc.err || fail rq
WL=res/rqwrong_${VN}_yard.json $PY $N/t69/rqchk69.py yard yard61 $YD $Y > res/rq_final_${VN}_yard.json 2>>logs/dsc.err || fail rq
mkdir -p res/holdlogs; for x in $HF/hold_*.jsonl; do cp $x res/holdlogs/${VN}_$(basename $x); done
cat $HF/*/time_*.txt | awk '{n+=$2; a+=$24; b+=$25; c+=$26; d+=$27; e+=$28} END {printf "T69/T70 steps ms/frame: tex snap %.2f, tex RQ candidates %.2f, cover/reveal (CRV or CRM) %.2f, CRM %.2f, MRG %.2f\n", 1000*a/n, 1000*b/n, 1000*c/n, 1000*d/n, 1000*e/n}' >> res/runtime_$VN.txt
cat $HF/*/bgstat_*.json | $PY -c "
import sys, re, json, collections; c=collections.Counter()
for l in re.findall(r'\"t70\": \{[^}]*\}', sys.stdin.read()): c.update({k: v for k, v in json.loads('{' + l + '}')['t70'].items() if not k.endswith('_t')})
print('T70 counters', dict(c))" >> res/runtime_$VN.txt
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q75SC_$VN.DONE; echo "DONE $(date)" >> $L

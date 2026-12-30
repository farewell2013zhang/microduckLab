#!/bin/zsh
# t68/q69f.sh HP VN: T68 final queue = t67/q67f.sh with hold69 + score69 + rqchk69 (re-acquisitions right / wrong) + T68 step timings.
# t67/q67f.sh HP VN: T67 FINAL queue (= t66/q66f.sh with $N/t72/hold72.py; yard scored with score67 (per-frame hit dump)), untuned sets, no decisions inside.
#  A hold64 (HP frozen on dev) on the T61e final C12_S3+S4 outputs: twin fresh s282+s283, vision-sim 64, yard y61, probe s233 chunk -> out/final/<set>
#  B scoring dsc61e / score61e (VN drawings of every wrong frame, FRJ dumps), heldchk64; C s233 check, mktab65, runtime; D videos.
#  Markers logs/Q64F.DONE | logs/Q64F.FAIL, log logs/q64f.log. <= 2 heavy processes.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t72; cd $D; T6=$N/t66; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HP=$1; VN=$2; [ -z "$VN" ] && exit 2
L=logs/q72f_$VN.log; rm -f logs/Q72F_$VN.DONE logs/Q72F_$VN.FAIL
fail() { echo "FAIL $* $(date)" >> logs/Q72F_$VN.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "queue start $(date) HP=$HP" >> $L; df -h / | tail -1 >> $L
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"
TW=(t59c_l_s282 t59d_l_s283)
SIM=($(cat $N/t59/logs/simtags.txt))
Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
I=$N/t72/out/${DETD:-det72}; F=out/final_$VN; rm -rf "${F:?}"; mkdir -p $F
H1=(${SIM[1,32]}); H2=(${SIM[33,-1]}); HPY=$N/t72/hold72.py; [ "$VN" = T72 ] && HPY=$N/t72/mrglog72.py
# ---- A hold
( IN=$I/fresh59/main1/C12_S3+S4 OUT=$F/fresh59 HLOG=$F/hold_fresh59.jsonl MRGLOG=$F/mrg_fresh59.pkl $PY $HPY fresh59 $TW > logs/h_${VN}_fresh59.log 2>&1 &&
  IN=$I/sim/main1/C12_S3+S4 OUT=$F/sim HLOG=$F/hold_sim1.jsonl MRGLOG=$F/mrg_sim1.pkl $PY $HPY sim $H1 > logs/h_${VN}_sim1.log 2>&1 &&
  IN=$I/dP/main1/C12_S3+S4 OUT=$F/dP HLOG=$F/hold_dP.jsonl MRGLOG=$F/mrg_dP.pkl $PY $HPY dP t42v_l_s233 > logs/h_${VN}_dP.log 2>&1 ) & a=$!
( IN=$I/sim/main1/C12_S3+S4 OUT=$F/sim HLOG=$F/hold_sim2.jsonl MRGLOG=$F/mrg_sim2.pkl $PY $HPY sim $H2 > logs/h_${VN}_sim2.log 2>&1 &&
  IN=$I/yard61/main1/C12_S3+S4 OUT=$F/yard61 HLOG=$F/hold_yard61.jsonl MRGLOG=$F/mrg_yard61.pkl $PY $HPY yard61 $Y > logs/h_${VN}_yard61.log 2>&1 ) & b=$!
wait $a || fail holdA; wait $b || fail holdB
echo "A hold done $(date)" >> $L
# ---- B scoring
REFN=$N/t59/out/sets; mkdir -p res/sets
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
V=${VN}_C12_S3+S4; TWD=$F/fresh59; SM=$F/sim; YD=$F/yard61
( FRJ=res/sets/frj_fresh59_cd_$V.json DRAWALL=1 DRAW=draw/fresh59cd_$V VNAME=$V $PY $T6/dsc61e.py t59 $REFN/fresh59/NEW $TWD $TW > res/sets/dsc_fresh59_cd_$V.json 2>>logs/dsc.err || exit 1
  for dom in seq held; do T=(${=DOMT[$dom]})
    FRJ=res/sets/frj_sim_${dom}_$V.json DRAWALL=1 DRAW=draw/sim_${dom}_$V VNAME=$V $PY $T6/dsc61e.py t59 $REFN/sim/NEW $SM $T > res/sets/dsc_sim_${dom}_$V.json 2>>logs/dsc.err || exit 1; done
  OUTD=$YD DRAW=1 $PY $N/t72/score72.py yard61 $V $Y > logs/score_yard61_$V.log 2>&1 || exit 1 ) & d1=$!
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
cat $F/*/time_*.txt | awk '{t+=$1; n+=$2; st+=$3; ts+=$4; tc+=$5} END {printf "hold65 %.1f s over %d frames = %.2f ms/frame (%d match steps, template %.1f s, colour %.1f s = %.2f ms/step)\n", t, n, 1000*t/n, st, ts, tc, 1000*(ts+tc)/st}' > res/runtime_$VN.txt
cat $F/hold_*.jsonl | $PY -c "
import sys, json, collections; c=collections.Counter(); n=collections.Counter()
for l in sys.stdin:
    d=json.loads(l); w=d['why'].split(' ')[0]; c[w]+=1; n[w]+=d['n']
print('hold ends', dict(c), 'held frames by end', dict(n))" >> res/runtime_$VN.txt
cat $F/*/time_*.txt | awk '{n+=$2; m+=$6; s+=$7; b+=$8; a+=$9; c+=$10; l+=$11; t+=$12; v+=$13; q+=$14; h+=$15} END {printf "steps ms/frame: move %.2f, light(T65 ST) %.2f, bg(held) %.2f, anchor %.2f, bg(confirmed) %.2f | T66 gain-light %.2f, satellite %.2f, virtual-static %.2f, light-anchor %.2f, shadow-on-confirmed %.2f\n", 1000*m/n, 1000*s/n, 1000*b/n, 1000*a/n, 1000*c/n, 1000*l/n, 1000*t/n, 1000*v/n, 1000*q/n, 1000*h/n}' >> res/runtime_$VN.txt
$PY $T6/bgsum65.py $F >> res/runtime_$VN.txt
cat $F/*/time_*.txt | awk '{n+=$2; d+=$16; f+=$17; w+=$18; u+=$19} END {printf "T67 steps ms/frame: deform step %.2f (incl. flow %.2f), scale test %.2f, update %.2f\n", 1000*d/n, 1000*f/n, 1000*w/n, 1000*u/n}' >> res/runtime_$VN.txt
$PY $N/t69/rqsum69.py $F/fresh59 $F/sim $F/yard61 $F/dP >> res/runtime_$VN.txt
cat $F/*/time_*.txt | awk '{n+=$2; g+=$20; r+=$21; c+=$22; q+=$23} END {printf "T68 steps ms/frame: DG checks %.3f, RQ dormant search %.2f (incl. candidate checks %.2f), whole RQ chain incl. re-acquired holds %.2f\n", 1000*g/n, 1000*r/n, 1000*c/n, 1000*q/n}' >> res/runtime_$VN.txt
WL=res/rqwrong_${VN}_twin.json $PY $N/t69/rqchk69.py t59 fresh59 $TWD $TW > res/rq_final_${VN}_twin.json 2>>logs/dsc.err || fail rq
WL=res/rqwrong_${VN}_sim.json $PY $N/t69/rqchk69.py t59 sim $SM $T2 > res/rq_final_${VN}_sim.json 2>>logs/dsc.err || fail rq
WL=res/rqwrong_${VN}_yard.json $PY $N/t69/rqchk69.py yard yard61 $YD $Y > res/rq_final_${VN}_yard.json 2>>logs/dsc.err || fail rq
mkdir -p res/holdlogs; for x in $F/hold_*.jsonl; do cp $x res/holdlogs/${VN}_$(basename $x); done
cat $F/*/time_*.txt | awk '{n+=$2; a+=$24; b+=$25; c+=$26; d+=$27; e+=$28} END {printf "T69/T70 steps ms/frame: tex snap %.2f, tex RQ candidates %.2f, cover/reveal (CRV or CRM) %.2f, CRM %.2f, MRG %.2f\n", 1000*a/n, 1000*b/n, 1000*c/n, 1000*d/n, 1000*e/n}' >> res/runtime_$VN.txt
cat $F/*/bgstat_*.json | $PY -c "
import sys, re, json, collections; c=collections.Counter()
for l in re.findall(r'\"t70\": \{[^}]*\}', sys.stdin.read()): c.update({k: v for k, v in json.loads('{' + l + '}')['t70'].items() if not k.endswith('_t')})
print('T70 counters', dict(c))" >> res/runtime_$VN.txt
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q72F_$VN.DONE; echo "DONE $(date)" >> $L

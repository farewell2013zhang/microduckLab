#!/bin/zsh
# t68/q69d.sh R HP: dev round R of hold67 (HP overrides on top of defaults; T66c = SHO=1, T67 = SHO=1,DH=1) on the T61e C12_S3+S4 dev outputs: twin s280+s281
# (t62/out/dev/base/tw), probe dP s217+s233 (t62 base dP), old yard dY y60c+y60f (t62 base dY), sim dev s310 + s321 boxes (t61e final sim).
# -> dsc61e / score61e vs the same T61e base, heldchk64 (held regions on / off target). Markers logs/Q70_R.DONE|FAIL, summary res/dev_R.txt.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t70; cd $D; T6=$N/t66; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=$1; export HP=$2; CODE=hold70
rm -f logs/Q70_$R.DONE logs/Q70_$R.FAIL; L=logs/q70$R.log
fail() { echo "FAIL $* $(date)" > logs/Q70_$R.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $R HP=$HP $(date)" >> $L; df -h / | tail -1 >> $L
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; O=out/dev/$R; rm -rf $O; mkdir -p $O
SD=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
( IN=$B/tw/main1/C12_S3+S4 OUT=$O/tw HLOG=$O/hold_tw.jsonl $PY $CODE.py fresh59 t59a_l_s280 t59b_l_s281 > logs/h_${R}_tw.log 2>&1 &&
  IN=$B/dP/main1/C12_S3+S4 OUT=$O/dP HLOG=$O/hold_dP.jsonl $PY $CODE.py dP t42v_l_s217 t42v_l_s233 > logs/h_${R}_dP.log 2>&1 ) & a=$!
( IN=$B/dY/main1/C12_S3+S4 OUT=$O/dY HLOG=$O/hold_dY.jsonl $PY $CODE.py dY y60c_l_s603 y60f_l_s606 > logs/h_${R}_dY.log 2>&1 &&
  IN=$SM OUT=$O/simdev HLOG=$O/hold_simdev.jsonl $PY $CODE.py sim $SD > logs/h_${R}_simdev.log 2>&1 ) & b=$!
wait $a || fail holdA; wait $b || fail holdB
echo "hold done $(date)" >> $L
( LIST=$O/list_tw.txt DRAWALL=1 DRAW=draw/dev_${R}_tw VNAME=T70$R $PY $T6/dsc61e.py t59 $B/tw/main1/C12_S3+S4 $O/tw t59a_l_s280 t59b_l_s281 > $O/sc_tw.json 2>>logs/dsc.err &&
  LIST=$O/list_simdev.txt DRAWALL=1 DRAW=draw/dev_${R}_simdev VNAME=T70$R $PY $T6/dsc61e.py t59 $SM $O/simdev $SD > $O/sc_simdev.json 2>>logs/dsc.err ) & a=$!
( LIST=$O/list_dP.txt DRAWALL=1 DRAW=draw/dev_${R}_dP VNAME=T70$R $PY $T6/dsc61e.py twin $B/dP/main1/C12_S3+S4 $O/dP t42v_l_s217 t42v_l_s233 > $O/sc_dP.json 2>>logs/dsc.err &&
  TD=$N/t60 OUTD=$O/dY DRAW=1 $PY score70.py devY dev${R}_T70 y60c_l_s603 y60f_l_s606 > logs/score_${R}_dY.log 2>&1 ) & b=$!
wait $a || fail scA; wait $b || fail scB
$PY $T6/heldchk64.py t59 fresh59 $O/tw t59a_l_s280 t59b_l_s281 > $O/hc_tw.json 2>>logs/dsc.err || fail hc
$PY $T6/heldchk64.py t59 sim $O/simdev $SD > $O/hc_simdev.json 2>>logs/dsc.err || fail hc
$PY $T6/heldchk64.py twin dP $O/dP t42v_l_s217 t42v_l_s233 > $O/hc_dP.json 2>>logs/dsc.err || fail hc
TD=$N/t60 $PY $T6/heldchk64.py yard dY $O/dY y60c_l_s603 y60f_l_s606 > $O/hc_dY.json 2>>logs/dsc.err || fail hc
: > res/dev_$R.txt; echo "HP=$HP" >> res/dev_$R.txt
for s in tw simdev dP; do $PY -c "
import json; d=json.load(open('$O/sc_$s.json')); r, n = d['refc'], d['newc']; h=json.load(open('$O/hc_$s.json'))
f=lambda c: f\"{c['false']}/{c['spill_major']}/{c['spill_minor']}/{c['hit']}/{c['seg_found']} of {c['seg']} osh {c['osh']}({c['mir']})+{c['refl']}\"
hf=sum(1 for x in d['fobj'] if x[2] >= 100000)
print('$s', 'base', f(r), '$R', f(n), 'held', h['held'], 'on', h['on'], 'wrong', h['wrong'], 'heldfalse_scored', hf)" >> res/dev_$R.txt; done
echo "dY $(grep SUMMARY logs/score_${R}_dY.log | grep -o "'false_frames': [0-9]*\|'spill_major': [0-9]*\|'spill_minor': [0-9]*\|'visits_found': [0-9]*\|'vm_hit': [0-9]*\|'seg_found': [0-9]*" | tr '\n' ' ') held $(cat $O/hc_dY.json)" >> res/dev_$R.txt
awk '$1=="t42v_l_s233" && $2>=2280 && $2<=2380' $O/list_dP.txt > res/s233_dev_$R.txt; echo "s233 2280-2380 lines $(wc -l < res/s233_dev_$R.txt) false/spill $(grep -c 'new=[a-z+_]*\(false\|spill\)' res/s233_dev_$R.txt)" >> res/dev_$R.txt
cat $O/*/time_*.txt | awk '{t+=$1; n+=$2; st+=$3; ts+=$4; tc+=$5} END {printf "hold %.1f s over %d frames = %.2f ms/frame (%d steps, template %.1f s, colour %.1f s)\n", t, n, 1000*t/n, st, ts, tc}' >> res/dev_$R.txt
cat $O/hold_*.jsonl | $PY -c "
import sys, json, collections; c=collections.Counter(); n=collections.Counter()
for l in sys.stdin:
    d=json.loads(l); w=d['why'].split(' ')[0]; c[w]+=1; n[w]+=d['n']
print('hold ends', dict(c), 'held frames by end', dict(n))" >> res/dev_$R.txt
cat $O/*/time_*.txt | awk '{n+=$2; m+=$6; s+=$7; b+=$8; a+=$9; c+=$10; l+=$11; t+=$12; v+=$13; q+=$14; h+=$15} END {printf "steps ms/frame: move %.2f, light %.2f, bg(held) %.2f, anchor %.2f, bg(confirmed) %.2f | T66 gain-light %.2f, satellite %.2f, virtual-static %.2f, light-anchor %.2f, shadow-on-confirmed %.2f\n", 1000*m/n, 1000*s/n, 1000*b/n, 1000*a/n, 1000*c/n, 1000*l/n, 1000*t/n, 1000*v/n, 1000*q/n, 1000*h/n}' >> res/dev_$R.txt
cat $O/*/bgstat_*.json | $PY -c "
import sys, json, re; t={'held': {}, 'conf': {}}
for l in re.findall(r'\{\"held.*?\}\}', sys.stdin.read()):
    d=json.loads(l)
    for k in t:
        for q, v in d[k].items():
            if q != 'unkl': t[k][q]=t[k].get(q,0)+v
print('bgstat', t)" >> res/dev_$R.txt
cat $O/*/time_*.txt | awk '{n+=$2; d+=$16; f+=$17; w+=$18; u+=$19} END {printf "T67 steps ms/frame: deform step %.2f (incl. flow %.2f), scale test %.2f, update %.2f\n", 1000*d/n, 1000*f/n, 1000*w/n, 1000*u/n}' >> res/dev_$R.txt
$PY ../t69/rqsum69.py $O >> res/dev_$R.txt
cat $O/*/time_*.txt | awk '{n+=$2; g+=$20; r+=$21; c+=$22; q+=$23} END {printf "T69 steps ms/frame: DG checks %.3f, RQ dormant search %.2f (incl. candidate checks %.2f), whole RQ chain incl. re-acquired holds %.2f\n", 1000*g/n, 1000*r/n, 1000*c/n, 1000*q/n}' >> res/dev_$R.txt
echo "rqchk tw $($PY ../t69/rqchk69.py t59 fresh59 $O/tw t59a_l_s280 t59b_l_s281 2>>logs/dsc.err) simdev $($PY ../t69/rqchk69.py t59 sim $O/simdev $SD 2>>logs/dsc.err) dP $($PY ../t69/rqchk69.py twin dP $O/dP t42v_l_s217 t42v_l_s233 2>>logs/dsc.err) dY $(TD=$N/t60 $PY ../t69/rqchk69.py yard dY $O/dY y60c_l_s603 y60f_l_s606 2>>logs/dsc.err)" >> res/dev_$R.txt
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q70_$R.DONE; echo "DONE $(date)" >> $L

#!/bin/zsh
# t68/q68q1.sh: T68 queue 1, no decisions inside: (1) probes (pictures only): hold68 T68a / T68b / T68 on yard y61a,b,c,h + sim wood_fast s300 /
# tile_fast s301, crops T66c | variant; (2) dev r0 (identity, SHO=1), r1a (RQ), r1b (DH+DG), r1 (both). Markers logs/Q1.DONE | logs/Q1.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t68; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/q1.log; T6=$N/t66
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q1.DONE logs/Q1.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q1.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
echo "start $(date)" >> $L; chk
I=$N/t61e/out/final; Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61h_l_s608); SP=(vs59seq_wood_fast_s300 vs59seq_tile_fast_s301)
typeset -A VH; VH[T68a]="SHO=1,RQ=1"; VH[T68b]="SHO=1,DH=1,DG=1"; VH[T68]="SHO=1,RQ=1,DH=1,DG=1"
pr() { O=out/probe/$1; rm -rf $O; mkdir -p $O
  HP=${VH[$1]} IN=$I/yard61/main1/C12_S3+S4 OUT=$O/yard61 HLOG=$O/hold_yard61.jsonl $PY hold68.py yard61 $Y > logs/probe_$1_y.log 2>&1 &&
  HP=${VH[$1]} IN=$I/sim/main1/C12_S3+S4 OUT=$O/sim HLOG=$O/hold_sim.jsonl $PY hold68.py sim $SP > logs/probe_$1_s.log 2>&1; }
( pr T68a ) & a=$!; ( pr T68b ) & b=$!; wait $a || fail probe_a; wait $b || fail probe_b
pr T68 || fail probe
echo "probe holds done $(date)" >> $L
C6=$T6/out/final_T66c; P=draw/probe; mkdir -p $P
{ for v in T68a T68; do $PY ../t67/crops.py yard61 y61c_l_s603 140-212:2 $P/yard_y61c_bird_140_212_T66c_vs_$v.jpg $C6/yard61 out/probe/$v/yard61; done
  for x in "y61h_l_s608:1:730-764:2" "y61a_l_s601:2:1096-1132:2" "y61b_l_s602:0:312-340:2" "y61a_l_s601:1:616-650:2" "y61h_l_s608:0:310-338:2"; do
    tg=${x%%:*}; r=${x#*:}; k=${r%%:*}; fr=${r#*:}
    K=$k $PY ../t67/crops.py yard61 $tg $fr $P/yard_${tg}_a${k}_${fr%%:*}_T66c_vs_T68.jpg $C6/yard61 out/probe/T68/yard61; done
  for v in T68b T68; do
    $PY $T6/cmp65.py sim vs59seq_wood_fast_s300 0 166 4 $C6/sim out/probe/$v/sim $P/sim_wood_fast_s300_T66c_vs_$v.jpg T66c $v
    $PY $T6/cmp65.py sim vs59seq_tile_fast_s301 0 166 4 $C6/sim out/probe/$v/sim $P/sim_tile_fast_s301_T66c_vs_$v.jpg T66c $v; done
  for v in T68a T68b T68; do echo "== $v"; $PY rqsum68.py out/probe/$v/yard61 out/probe/$v/sim
    $PY rqchk68.py yard yard61 out/probe/$v/yard61 $Y; $PY rqchk68.py t59 sim out/probe/$v/sim $SP
    $PY $T6/heldchk64.py t59 sim out/probe/$v/sim $SP; $PY $T6/heldchk64.py yard yard61 out/probe/$v/yard61 $Y
    grep '"kind"' out/probe/$v/hold_*.jsonl | cut -c1-260; done
  echo "== T66c"; $PY $T6/heldchk64.py t59 sim $C6/sim $SP; $PY $T6/heldchk64.py yard yard61 $C6/yard61 $Y; } > logs/probe.log 2>&1
echo "probe pictures done $(date)" >> $L; chk
./q68d.sh r0 "SHO=1" || fail r0
./q68d.sh r1a "SHO=1,RQ=1" || fail r1a; chk
./q68d.sh r1b "SHO=1,DH=1,DG=1" || fail r1b
./q68d.sh r1 "SHO=1,RQ=1,DH=1,DG=1" || fail r1; chk
echo "DONE $(date)" > logs/Q1.DONE; echo "DONE $(date)" >> $L

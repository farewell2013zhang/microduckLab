#!/bin/zsh
# t40/q2.sh: T40 offline evaluation queue (no decisions inside). Arm bs40 = c3m3 + BSCORE=res/model_L.json:THR (res/select.txt).
# 1 flag-off sim checks (trk_s31 / trk_s34 one sequence each vs c3m3 rows); 2 proxy of the deployed model on old 12; 3 gated twin replays
# new 12 + old 12 (2 parallel) + scoring + chk40 (gated rows == exact proxy) + eval40 tables; 4 live REPLAY checks (flag off vs c3c,
# flag on vs offline gated rows); 5 sim t31 5 domains E/S, t34 long E/S (2 parallel) + sim40 table. Markers t40/logs/Q2.DONE | Q2.FAIL.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q2 FAIL $* $(date)"; touch t40/logs/Q2.FAIL; exit 1; }
diskok() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"; echo "disk free ${free}G"; }
read MOD THR < t40/res/select.txt; M=$N/t40/res/model_$MOD.json; SPEC=$M:$THR; ARM=bs40
NEW="$(for a in b f1 f2 f12; do for s in 37 39 42; do echo -n "t9n${a}_l_s$s "; done; done)"; OLD="${NEW//t9n/t9}"
echo "Q2 start $(date) spec $SPEC"; diskok
# 1 flag-off sim checks
source t31/arm_env.sh
(cd t31 && env $E MEARN=1 MFAIL=1 MUNK=1 SIMSTEP=E OUTD=$N/t40/out $PY trk_s31.py photo/photo_test/s9000 off40 > $N/t40/logs/off_s31.log 2>&1) || fail off_s31
$PY t40/cmp40.py t40/out/photo__photo_test__s9000_E.trk_off40.jsonl t31/out/photo__photo_test__s9000_E.trk_c3m3.jsonl > t40/res/chk_off_sim.txt
(cd t34 && T31_TEX=$N/t34/tex env $E MEARN=1 MFAIL=1 MUNK=1 SIMSTEP=E OUTD=$N/t40/out $PY trk_s34.py long/long34/s5150 off40 > $N/t40/logs/off_s34.log 2>&1) || fail off_s34
$PY t40/cmp40.py t40/out/long__long34__s5150_E.trk_off40.jsonl t34/out/long__long34__s5150_E.trk_c3m3.jsonl >> t40/res/chk_off_sim.txt
cat t40/res/chk_off_sim.txt
# 2 proxy old
$PY t40/fit40.py proxy old $M $THR > /dev/null 2>&1 || fail proxy_old
$PY t40/fit40.py proxy new $M $THR > /dev/null 2>&1 || fail proxy_new
# 3 gated twin replays
(./t40/rp40.sh $ARM "BSCORE=$SPEC" "$NEW" 1 > t40/logs/rp_new.log 2>&1) & p1=$!
(./t40/rp40.sh $ARM "BSCORE=$SPEC" "$OLD" 1 > t40/logs/rp_old.log 2>&1) & p2=$!
wait $p1; wait $p2
grep -q "RP40 $ARM DONE" t40/logs/rp_new.log && grep -q "RP40 $ARM DONE" t40/logs/rp_old.log || fail twin_replays
$PY t40/chk40.py $ARM $M $THR ${=NEW} ${=OLD} > t40/res/chk_proxy.txt 2>&1 || fail chk40; tail -1 t40/res/chk_proxy.txt
$PY t40/eval40.py new c3c $ARM > t40/res/eval_new.md 2>&1 || fail eval_new
$PY t40/eval40.py old c3c $ARM > t40/res/eval_old.md 2>&1 || fail eval_old
cat t40/res/eval_new.md t40/res/eval_old.md; diskok
# 4 live REPLAY checks (t9b_l_s37)
(cd t34 && ./chkl34.sh t40off "MEARN=1 MFAIL=1 MUNK=1") && $PY t29/cmpl29.py t34/chk/t40off.jsonl t28/out/t9b_l_s37.trk_rp_c3c.jsonl > t40/res/chkl_off.txt 2>&1
(cd t34 && ./chkl34.sh t40on "MEARN=1 MFAIL=1 MUNK=1 BSCORE=$SPEC") && $PY t29/cmpl29.py t34/chk/t40on.jsonl t40/out/t9b_l_s37.trk_rp_$ARM.jsonl > t40/res/chkl_on.txt 2>&1
tail -1 t40/res/chkl_off.txt t40/res/chkl_on.txt; grep "T40 BSCORE" t34/logs/chk_t40on.log
# 5 sim
X="MEARN=1 MFAIL=1 MUNK=1 BSCORE=$SPEC"
(cd t31 && ./run31.sh $ARM "$X" E) > t40/logs/sim_E.log 2>&1 & p1=$!
(cd t31 && ./run31.sh $ARM "$X" S) > t40/logs/sim_S.log 2>&1 & p2=$!
wait $p1; wait $p2; grep -q DONE t40/logs/sim_E.log && grep -q DONE t40/logs/sim_S.log || fail sim5
(cd t34 && ./run34.sh $ARM "$X" E long) > t40/logs/siml_E.log 2>&1 & p1=$!
(cd t34 && ./run34.sh $ARM "$X" S long) > t40/logs/siml_S.log 2>&1 & p2=$!
wait $p1; wait $p2; grep -q DONE t40/logs/siml_E.log && grep -q DONE t40/logs/siml_S.log || fail simlong
$PY t40/sim40.py $ARM > /dev/null 2>&1 || fail sim40
cat t40/res/sim40_$ARM.md; diskok
touch t40/logs/Q2.DONE; echo "Q2 DONE $(date)"

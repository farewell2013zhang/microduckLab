#!/bin/zsh
# t43/q3.sh: T43 step 2 checks + step 3 offline evaluation, all under background QoS, one heavy job at a time. Marker logs/Q3.DONE | Q3.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "Q3 FAIL $* $(date)"; touch t43/logs/Q3.FAIL; exit 1; }
diskok() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"; echo "disk free ${free}G"; }
SPEC=g:0.2:3:8:1:strict:30:5:3:6:0.3:1:20; ARM=em43
NEW="$(for a in b f1 f2 f12; do for s in 37 39 42; do echo -n "t9n${a}_l_s$s "; done; done)"; OLD="${NEW//t9n/t9}"
echo "Q3 start $(date) $SPEC"; diskok
# 1 flag-off checks: offline twin (1 rec), sim s31 / s34 (1 seq each) vs baseline rows
./t43/rp43.sh off "" "t9nb_l_s42" > t43/logs/off.log 2>&1 || fail off
$PY t40/cmp40.py t43/out/t9nb_l_s42.trk_rp_off.jsonl t28/out/t9nb_l_s42.trk_rp_c3c.jsonl > t43/res/chk_off.txt 2>&1
source t31/arm_env.sh
(cd t31 && env $E MEARN=1 MFAIL=1 MUNK=1 SIMSTEP=E OUTD=$N/t43/out taskpolicy -b $PY trk_s31.py photo/photo_test/s9000 off43 > $N/t43/logs/off_s31.log 2>&1) || fail off_s31
$PY t40/cmp40.py t43/out/photo__photo_test__s9000_E.trk_off43.jsonl t31/out/photo__photo_test__s9000_E.trk_c3m3.jsonl >> t43/res/chk_off.txt
(cd t34 && T31_TEX=$N/t34/tex env $E MEARN=1 MFAIL=1 MUNK=1 SIMSTEP=E OUTD=$N/t43/out taskpolicy -b $PY trk_s34.py long/long34/s5150 off43 > $N/t43/logs/off_s34.log 2>&1) || fail off_s34
$PY t40/cmp40.py t43/out/long__long34__s5150_E.trk_off43.jsonl t34/out/long__long34__s5150_E.trk_c3m3.jsonl >> t43/res/chk_off.txt
cat t43/res/chk_off.txt
# 2 arm twin replays new 12 then old 12 (scored)
./t43/rp43m.sh $ARM "EMO=$SPEC" "$NEW" 1 > t43/logs/rp_new.log 2>&1 || fail rp_new
taskpolicy -b $PY t43/eval43.py new c3c $ARM > t43/res/eval_new.md 2>&1 || fail eval_new; cat t43/res/eval_new.md
taskpolicy -b $PY t43/slow43.py new c3c $ARM > t43/res/slow_new.md 2>&1; cat t43/res/slow_new.md
./t43/rp43m.sh $ARM "EMO=$SPEC" "$OLD" 1 > t43/logs/rp_old.log 2>&1 || fail rp_old
taskpolicy -b $PY t43/eval43.py old c3c $ARM > t43/res/eval_old.md 2>&1 || fail eval_old; cat t43/res/eval_old.md
taskpolicy -b $PY t43/slow43.py old c3c $ARM > t43/res/slow_old.md 2>&1; cat t43/res/slow_old.md
grep -h "T43 EMO" t43/logs/trk_*_$ARM.log > t43/res/emo_stats.txt
diskok
# 3 live REPLAY checks (t9b_l_s37): flag off vs c3c rows, flag on vs offline arm rows
(cd t34 && taskpolicy -b ./chkl34.sh t43off "MEARN=1 MFAIL=1 MUNK=1") && $PY t29/cmpl29.py t34/chk/t43off.jsonl t28/out/t9b_l_s37.trk_rp_c3c.jsonl > t43/res/chkl_off.txt 2>&1
(cd t34 && taskpolicy -b ./chkl34.sh t43on "MEARN=1 MFAIL=1 MUNK=1 EMO=$SPEC") && $PY t29/cmpl29.py t34/chk/t43on.jsonl t43/out/t9b_l_s37.trk_rp_$ARM.jsonl > t43/res/chkl_on.txt 2>&1
tail -1 t43/res/chkl_off.txt t43/res/chkl_on.txt; grep "T43 EMO" t34/logs/chk_t43on.log
# 4 sim (sequential)
X="MEARN=1 MFAIL=1 MUNK=1 EMO=$SPEC"
(cd t31 && taskpolicy -b ./run31.sh $ARM "$X" E) > t43/logs/sim_E.log 2>&1; grep -q DONE t43/logs/sim_E.log || fail simE
(cd t31 && taskpolicy -b ./run31.sh $ARM "$X" S) > t43/logs/sim_S.log 2>&1; grep -q DONE t43/logs/sim_S.log || fail simS
(cd t34 && taskpolicy -b ./run34.sh $ARM "$X" E long) > t43/logs/siml_E.log 2>&1; grep -q DONE t43/logs/siml_E.log || fail simlE
(cd t34 && taskpolicy -b ./run34.sh $ARM "$X" S long) > t43/logs/siml_S.log 2>&1; grep -q DONE t43/logs/siml_S.log || fail simlS
taskpolicy -b $PY t43/sim43.py $ARM > /dev/null 2>&1 || fail sim43; cat t43/res/sim43_$ARM.md
# 5 error pictures (new 12)
taskpolicy -b $PY t43/draw43.py new c3c $ARM 6 > t43/res/draw_new.txt 2>&1 || fail draw; cat t43/res/draw_new.txt
diskok; touch t43/logs/Q3.DONE; echo "Q3 DONE $(date)"

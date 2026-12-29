#!/bin/zsh
# t39/qB39.sh: T39 offline worker. (1) TURNDEF grid on the OLD 12 tuning recordings (t28/rp28.sh, v38 rescore) + eval39 old; selection rule
# (written before results): among arms with rec-mean fk diff >= -6.0 the one with the lowest rec-mean AW/trk diff (none: the smallest fk loss);
# -> t39/res/select.txt. (2) post39 for each new recording as qA finishes it (truth, rs, net cache t39/cache, c3c replay). (3) all grid arms on
# the new 12 + eval39 new. (4) chosen arm on vision-sim: t31 5 domains E and S, t34 long E and S. Markers t39/logs/B.ok | B.fail.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
fail() { echo "qB FAIL $* $(date)"; touch t39/logs/B.fail; exit 1; }
OLD=($(for a in b f1 f2 f12; do for s in 37 39 42; do echo t9${a}_l_s$s; done; done)); NEW=(${OLD//t9/t9n})
GRID=(60:30 45:30 90:30 60:20 45:20 90:20)
echo "qB start $(date)"
names=()
for g in $GRID; do nm=td${g/:/}; names+=($nm)
  (cd t28 && ./rp28.sh $nm "TURNDEF=$g") > t39/logs/rp_old_$nm.log 2>&1 || fail "grid $nm"
  $PY t39/rescore39.py t28/sc $nm $OLD > /dev/null 2>&1 || fail "rescore $nm"
  echo "grid $nm done $(date +%T)"
done
$PY t39/eval39.py old c3c $names > t39/res/grid_old.md 2>&1 || fail eval_old
$PY t39/select39.py || fail select
cat t39/res/select.txt
ARM=$(awk '{print $1}' t39/res/select.txt); SPEC=$(awk '{print $2}' t39/res/select.txt)
for T in $NEW; do
  until [ -f t39/logs/rec_$T.ok ]; do [ -f t39/logs/A.fail ] && fail "qA failed before $T"; sleep 60; done
  [ -f t28/sc/frames_${T}_rp_c3c_v38.npz ] || ./t39/post39.sh $T > t39/logs/post39_$T.log 2>&1 || fail "post39 $T"
  echo "post39 $T done $(date +%T)"; df -h ~ | tail -1
done
for g in $GRID; do nm=td${g/:/}
  (cd t28 && ./rp28.sh $nm "TURNDEF=$g NETCACHE=$N/t39/cache" "$NEW") > t39/logs/rp_new_$nm.log 2>&1 || fail "new $nm"
  $PY t39/rescore39.py t28/sc $nm $NEW > /dev/null 2>&1 || fail "rescore new $nm"
done
$PY t39/eval39.py new c3c $names > t39/res/grid_new.md 2>&1 || fail eval_new
echo "twin done $(date)"
X="MEARN=1 MFAIL=1 MUNK=1 TURNDEF=$SPEC"
(cd t31 && ./run31.sh $ARM "$X" E) > t39/logs/sim_E.log 2>&1 || fail simE
(cd t31 && ./run31.sh $ARM "$X" S) > t39/logs/sim_S.log 2>&1 || fail simS
(cd t34 && ./run34.sh $ARM "$X" E long) > t39/logs/siml_E.log 2>&1 || fail simlE
(cd t34 && ./run34.sh $ARM "$X" S long) > t39/logs/siml_S.log 2>&1 || fail simlS
touch t39/logs/B.ok; echo "qB DONE $(date)"

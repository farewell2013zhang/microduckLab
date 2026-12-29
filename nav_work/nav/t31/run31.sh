#!/bin/zsh
# t31/run31.sh ARM "ENV" SETTING [DOMAINS]: replay every sim sequence of DOMAINS (default: all 5) with the h2 c3 env (arm_env.sh) + ENV,
# SIMSTEP=SETTING (E exact | S sensor model), then score (sc31.py). Net cache t31/cache/<tag> (built by the first arm, read after; arm-independent).
# Skips sequences already scored. Prints wall time. Usage for a new tracker change: run31.sh myarm "FLAG=1 ..." E ; then fin31.py c3 myarm E.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t31
source ./arm_env.sh
A=$1; X=(${=2}); ST=$3; DOMS=${4:-"simrec simreal photo style t13c"}
t0=$(date +%s)
for D in ${=DOMS}; do
  for Q in $($PY -c "import sys; sys.path.insert(0,'.'); import sim31; print(' '.join(sim31.seqs('$D')))"); do
    free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    T=${Q//\//__}_$ST
    [ -f sc/${T}_$A.json ] && continue
    env $E $X SIMSTEP=$ST $PY trk_s31.py $Q $A > logs/trk_${T}_$A.log 2>&1 && $PY sc31.py $Q $ST $A > logs/sc_${T}_$A.log 2>&1
    rc=$?; [ $rc -ne 0 ] && { echo "FAIL $Q rc=$rc"; exit 2; }
  done
  echo "$A $ST $D done $(date +%T)"
done
echo "RUN31 $A $ST DONE wall_s $(( $(date +%s) - t0 ))"

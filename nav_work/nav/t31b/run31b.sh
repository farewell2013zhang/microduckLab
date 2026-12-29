#!/bin/zsh
# t31b/run31b.sh ARM "ENV" SETTING [DOMAINS]: = t31/run31.sh with t31b/trk_s31b.py + sc31b.py (out t31b/out, scores t31b/sc), textures in t31b/tex.
# Base env = h2 c3 (t31/arm_env.sh); c3m3 arms pass MEARN=1 MFAIL=1 MUNK=1 in ENV. NETCACHE from ENV (default t31/cache = plain Be7f).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t31b
source /Users/samsung-pc/MicroduckLab/nav_work/nav/t31/arm_env.sh
export T31_TEX=/Users/samsung-pc/MicroduckLab/nav_work/nav/t31b/tex
A=$1; X=(${=2}); ST=$3; DOMS=${4:-"simrec simreal photo style t13c"}
t0=$(date +%s)
for D in ${=DOMS}; do
  for Q in $($PY -c "import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'); import sim31; print(' '.join(sim31.seqs('$D')))"); do
    free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    T=${Q//\//__}_$ST
    [ -f sc/${T}_$A.json ] && continue
    env $E $X SIMSTEP=$ST $PY trk_s31b.py $Q $A > logs/trk_${T}_$A.log 2>&1 && $PY sc31b.py $Q $ST $A > logs/sc_${T}_$A.log 2>&1
    rc=$?; [ $rc -ne 0 ] && { echo "FAIL $Q rc=$rc"; exit 2; }
  done
  echo "$A $ST $D done $(date +%T)"
done
echo "RUN31B $A $ST DONE wall_s $(( $(date +%s) - t0 ))"

#!/bin/zsh
# 17.47d A2: all stress with LOOP_RETURN=0 (user 2026-12-02 OK), after batch_A
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
until grep -q "A DONE" g/batch_A.log; do sleep 30; done
df -h / | tail -1
echo "== alr0 s8 all stress LOOP_RETURN=0"
LOOP_RETURN=0 EXPLORE_S=300 STL=1 SG=1,0.03 SLAG=30 STI=1,0.5 YR=1 TAG=alr0 ./run_g20S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static|retro"
echo A2 DONE

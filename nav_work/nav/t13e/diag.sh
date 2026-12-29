#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13e
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for t in none dim gam desat wb blur; do TX=$t $PY diag_tx.py Be7f x twinval 2>&1 | tail -1; done
for t in none bright clip satup blur; do TX=$t $PY diag_tx.py Be7f x genval,simval 2>&1 | tail -1; done
echo DIAG DONE

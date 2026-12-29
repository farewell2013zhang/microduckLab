#!/bin/zsh
# T32 step 1b: after q32a: (1) half resolution checks (SCALE=0.5) on the 12 twin recs; (2) sim sanity (full res) on simrec (22) + first 20 t13c seqs. 2 parallel.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t32
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
while ! grep -q 'Q32A' logs/q32a.log; do sleep 60; done
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "Q32B FAIL disk $free"; exit 1; }
TAGS=$(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo "${a}_l_s$s"; done; done)
echo $TAGS | tr ' ' '\n' | xargs -P 2 -I{} zsh -c "SCALE=0.5 NS=6 $PY chk32x.py {} surface,be7f,none > logs/chkh_{}.log 2>&1 || echo FAILREC {}"
echo "half done $(date +%T) $(grep -l 'CHK32 DONE' logs/chkh_*.log | wc -l)"
SEQS=$($PY -c "import sys; sys.path.insert(0,'../t31'); import sim31; print(' '.join(sim31.seqs('simrec') + sim31.seqs('t13c')[:20]))")
echo $SEQS | tr ' ' '\n' | xargs -P 2 -I{} zsh -c "NS=2 $PY chk32sx.py {} surface,be7f,none > logs/chks_\$(echo {} | tr / _).log 2>&1 || echo FAILSEQ {}"
n=$(grep -l 'CHK32 DONE' logs/chks_*.log | wc -l); echo "sim done $n"
[ $n -ge 40 ] && echo Q32B DONE || echo Q32B FAIL

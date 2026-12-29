#!/bin/zsh
# t42b/q42b.sh BB: 24 online pairs arm t42g (FIXATE as T42 + BAN42B=BB + FOLLOW_FIXATE=1, frames kept only -3..+3 s around key events (clip42g.py --prune)) vs t34s and vs t42f,
# finl40 tables + stats42b. Marker logs/Q42B.DONE|FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t42b; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
BB=$1; rm -f logs/Q42B.DONE logs/Q42B.FAIL
S="214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246"
KEEPF=1 PRUNE=1 ./ql42bp.sh t42g "$S" 45:20:4:1.6:0.25:3:6:turn:0.05 $BB QL42G > logs/ql42g.out 2>&1
[ -f logs/QL42G.DONE ] || { echo ql > logs/Q42B.FAIL; exit 1; }
cd $N; FINB=t34s $PY t40/finl40.py $(echo $S | tr ' ' ',') t42g > t42b/res/finl42g.txt 2>&1 || { echo finl > t42b/logs/Q42B.FAIL; exit 1; }
FINB=t42f $PY t40/finl40.py $(echo $S | tr ' ' ',') t42g > t42b/res/finl42g_vs_t42f.txt 2>&1
$PY t42b/stats42b.py $(for s in ${=S}; do echo t42g_l_s$s; done) > t42b/res/stats42g.txt 2>&1
$PY t42b/k3dec42.py t34s t42f t42g > t42b/res/k3dec42.txt 2>&1
echo "DONE $(date)" > t42b/logs/Q42B.DONE

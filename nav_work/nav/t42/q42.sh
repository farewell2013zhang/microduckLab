#!/bin/zsh
# t42/q42.sh: flag-off sidecar re-check, then 24 online pairs arm t42f (FIXATE 45:20:4:1.6:0.25:3:6:turn:0.05 + FOLLOW_FIXATE=1) vs t34s, table + stats. Marker logs/Q42.DONE|FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t42; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/Q42.DONE logs/Q42.FAIL logs/CHK.DONE chk/pre.jsonl chk/off.jsonl chk/on.jsonl
./chk42.sh; grep -q "OK" res/chk_off.txt || { echo chk > logs/Q42.FAIL; exit 1; }
S="214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246"
./ql42.sh t42f "$S" 45:20:4:1.6:0.25:3:6:turn:0.05 QL42 > logs/ql42.out 2>&1
[ -f logs/QL42.DONE ] || { echo ql > logs/Q42.FAIL; exit 1; }
cd $N; FINB=t34s $PY t40/finl40.py $(echo $S | tr ' ' ',') t42f > t42/res/finl42.txt 2>&1 || { echo finl > t42/logs/Q42.FAIL; exit 1; }
$PY t42/stats42.py $(for s in ${=S}; do echo t42f_l_s$s; done) > t42/res/stats42f.txt 2>&1
$PY t42/stats42.py $(for s in ${=S}; do echo t34s_l_s$s; done) > /dev/null 2>&1
echo "DONE $(date)" > t42/logs/Q42.DONE

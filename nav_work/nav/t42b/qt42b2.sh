#!/bin/zsh
# t42b/qt42b.sh ARM BB MARK: tuning round on seeds 256-259 (frames kept). Waits for the running t42v queue (t42/logs/vid42.DONE|FAIL)
# and the flag check (logs/CHK.DONE, res/chk_off.txt two OK lines). Marker logs/MARK.DONE|FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t42b; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
A=$1; BB=$2; M=$3; rm -f logs/$M.DONE logs/$M.FAIL
until [ -f $N/t42/logs/vid42.DONE -o -f $N/t42/logs/vid42.FAIL ]; do sleep 60; done
until [ -f logs/CHK.DONE ]; do sleep 30; done
[ "$(grep -c OK res/chk_off.txt)" = "2" ] || { echo chk > logs/$M.FAIL; exit 1; }
S="260 261 262 263"
KEEPF=1 ./ql42b.sh $A "$S" 45:20:4:1.6:0.25:3:6:turn:0.05 $BB QL_$A > logs/ql_$A.out 2>&1
[ -f logs/QL_$A.DONE ] || { echo ql > logs/$M.FAIL; exit 1; }
cd $N; $PY t42b/stats42b.py $(for s in ${=S}; do echo ${A}_l_s$s; done) > t42b/res/stats_$A.txt 2>&1
echo "DONE $(date)" > t42b/logs/$M.DONE

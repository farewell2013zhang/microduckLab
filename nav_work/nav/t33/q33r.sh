#!/bin/zsh
# t33/q33r.sh: DIAGNOSTIC only (not an adopt candidate; the calibration rule is fixed): Bf33raw = Bf33 before the calib7t moving-bias
# shift (+0.668). Twin rp29 (arm bf33r, own NETCACHE) -> net22 / diag33 / sum33 / fin29. Marker logs/Q33R.DONE|FAIL.
setopt nullglob
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; T=$N/t33; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; cd $T
fail() { echo "FAIL $* $(date +%T)" > logs/Q33R.FAIL; exit 1 }
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail disk
RA="t9b_l_s37 t9b_l_s39 t9b_l_s42 t9f1_l_s37 t9f1_l_s39 t9f1_l_s42"; RB="t9f2_l_s37 t9f2_l_s39 t9f2_l_s42 t9f12_l_s37 t9f12_l_s39 t9f12_l_s42"
mkdir -p cache_twin_Bf33raw
(cd $N/t29 && ./rp29.sh bf33r "NET=Bf33raw NETCACHE=$T/cache_twin_Bf33raw" "$RA" > $T/logs/rp_bf33r_a.out 2>&1) & pa=$!
(cd $N/t29 && ./rp29.sh bf33r "NET=Bf33raw NETCACHE=$T/cache_twin_Bf33raw" "$RB" > $T/logs/rp_bf33r_b.out 2>&1) & pb=$!
wait $pa; wait $pb
grep -q "RP29 bf33r DONE" logs/rp_bf33r_a.out && grep -q "RP29 bf33r DONE" logs/rp_bf33r_b.out || fail rp
$PY $N/t22/net22.py Bf33raw $T/cache_twin_Bf33raw > logs/net22_Bf33raw.log 2>&1 || fail net22
$PY diag33.py twin Bf33raw $T/cache_twin_Bf33raw bf33r > res/diag_Bf33raw_twin.txt 2>&1 || fail diag
$PY sum33.py Be7f Bf33raw > logs/sum33_Bf33raw.log 2>&1 || fail sum
$PY $N/t29/fin29.py c3c bf33r > res/fin29_bf33r.txt 2>&1 || fail fin29
$PY draw33.py Bf33raw $T/cache_twin_Bf33raw 6 > logs/draw33_Bf33raw.log 2>&1
echo "Q33R DONE $(date +%T)" > logs/Q33R.DONE

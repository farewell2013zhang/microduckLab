#!/bin/zsh
# t63/q63r2.sh: probe d (ball clips, GVER=1) then dev round r2. Marker logs/Q63R2.DONE|FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t63
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 8 ] && { echo disk > logs/Q63R2.FAIL; exit 1; }
./qprobe.sh d NEW+S1+S2+S3+S4+OVX=0+CVR+BC; [ -f logs/QP_d.DONE ] || { echo probe > logs/Q63R2.FAIL; exit 1; }
./q63d.sh r2 +BC; [ -f logs/Q63_r2.DONE ] || { echo dev > logs/Q63R2.FAIL; exit 1; }
echo "DONE $(date)" > logs/Q63R2.DONE

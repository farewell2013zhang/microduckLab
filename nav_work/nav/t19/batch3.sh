#!/bin/zsh
# T19 batch 3: DEC/CONF comparison (c3r and trg5 +DEC=d:20:2 CONF=k:2:1), then why/draw of wrong types, blob stats for REFL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t19; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
df -h /System/Volumes/Data | tail -1
SH="SHOLD=mem:150:0:1:0.5"; DC="DEC=d:20:2:2 CONF=k:2:1"
./rp19b.sh dc3 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 $SH DEC=d:20:2 CONF=k:2:1" > logs/b_dc3.out 2>&1 &
./rp19b.sh dtrg5 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 $SH TRG=5 DEC=d:20:2 CONF=k:2:1" > logs/b_dtrg5.out 2>&1 &
wait
$PY sum19b.py c3r dc3 trg5 dtrg5 > res/dec19.txt 2>&1; $PY sum19b.py trg5 dtrg5 >> res/dec19.txt 2>&1
$PY sum19b.py c3r te3 a3 t5a3 rf0 rf35 trg3 trg4 trg5 trg7 trg5p trg5a trg5te3 trg5te2 dc3 dtrg5 > res/table19.txt 2>&1
$PY why19.py off c3r trg5 dc3 dtrg5 > res/why19.txt 2>&1
for a in c3r trg5 dtrg5; do $PY draw19w.py off $a 2 > logs/draw_$a.log 2>&1; done
$PY blobs19.py $PWD/cache_refl0 t9b_l_s42 > res/blobs_refl0_s42.txt 2>&1; $PY blobs19.py $PWD/cache_real t9b_l_s42 > res/blobs_real_s42.txt 2>&1
echo BATCH3 DONE

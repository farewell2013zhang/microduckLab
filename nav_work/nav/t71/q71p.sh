#!/bin/zsh
# t71/q71p.sh: post queue after q71q1 (no decisions): (1) per-frame ALLF dumps (dsc70 ALLF FRJ) T70 + T71 twin / sim; (2) mktab71;
# (3) oosrisk71 on final + dev events; (4) drawings: changed error frames, oos71 events; (5) videos. Markers logs/QP.DONE | logs/QP.FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t71; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qp.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QP.DONE logs/QP.FAIL
fail() { echo "FAIL $* $(date)" > logs/QP.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
echo "start $(date)" >> $L; df -h / | tail -1 >> $L
[ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"
until [ -f logs/Q1.DONE ] || [ -f logs/Q1.FAIL ]; do sleep 30; done
[ -f logs/Q1.FAIL ] && fail "Q1 failed"
# score70 writes into t70/res/sets and t70/draw: move the T71 files here, then redo false_all summary + bird
for x in $N/t70/res/sets/*T71*(N); do mv $x res/sets/; done
for x in $N/t70/draw/*T71*(N); do mv $x draw/; done
# q71d r1 scored dY under the T70 name devr1_T70 in t70: move those (T71 dev r1) here, restore the T70 originals from res/t70_devY_backup
for x in $N/t70/res/sets/*devY_devr1_T70*(N); do b=$(basename $x); [ $x -nt res/t70_devY_backup/$b ] && mv $x res/sets/${b/devr1_T70/devr1_T71}; cp -p res/t70_devY_backup/$b $N/t70/res/sets/$b; done
[ $N/t70/draw/devY_devr1_T70 -nt res/t70_devY_backup/draw_devY_devr1_T70 ] && { rm -rf draw/devY_devr1_T71; mv $N/t70/draw/devY_devr1_T70 draw/devY_devr1_T71; cp -rp res/t70_devY_backup/draw_devY_devr1_T70 $N/t70/draw/devY_devr1_T70; }
echo "t70 dY files restored $(ls $N/t70/res/sets/*devY_devr1_T70* | wc -l)" >> $L
$PY falseall71.py T70 T71 >> $L 2>&1 || fail falseall
$PY $N/t69/birdhit69.py $N/t70/res/sets/score61_yard61_T70_C12_S3+S4.json res/sets/score61_yard61_T71_C12_S3+S4.json > res/bird_final.txt 2>&1
TW=(t59c_l_s282 t59d_l_s283); REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
mkdir -p res/allf
allf() { local VN=$1 F=$2
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
( allf T70 $N/t70/out/final_T70 ) & a=$!; ( allf T71 out/final_T71 ) & b=$!
wait $a || fail allfT70; wait $b || fail allfT71
echo "allf done $(date)" >> $L
$PY mktab71.py > logs/mktab71.log 2>&1 || fail mktab
I=$N/t61e/out/final; X=out/det71; B=$N/t62/out/dev/base; XD=out/dev/det_r1
$PY oosrisk71.py res/oosrisk_final.json fresh59:$X/oos_fresh59.jsonl:$I/fresh59/main1/C12_S3+S4:$X/fresh59/main1/C12_S3+S4 \
  sim:$X/oos_sim1.jsonl:$I/sim/main1/C12_S3+S4:$X/sim/main1/C12_S3+S4 sim:$X/oos_sim2.jsonl:$I/sim/main1/C12_S3+S4:$X/sim/main1/C12_S3+S4 \
  yard61:$X/oos_yard61.jsonl:$I/yard61/main1/C12_S3+S4:$X/yard61/main1/C12_S3+S4 > logs/oosrisk_final.log 2>&1 || fail risk1
$PY oosrisk71.py res/oosrisk_dev.json fresh59:$XD/oos_tw.jsonl:$B/tw/main1/C12_S3+S4:$XD/tw sim:$XD/oos_simdev.jsonl:$N/t61e/out/final/sim/main1/C12_S3+S4:$XD/simdev \
  dY:$XD/oos_dY.jsonl:$B/dY/main1/C12_S3+S4:$XD/dY dP:$XD/oos_dP.jsonl:$B/dP/main1/C12_S3+S4:$XD/dP > logs/oosrisk_dev.log 2>&1 || echo "risk dev failed" >> $L
echo "risk done $(date)" >> $L
# drawings: changed error frames (original | T70 | T71)
$PY draw71.py res/changed71_list.txt draw > logs/draw_changed.log 2>&1 || fail drawch
# oos71 events: input det | det71 | T70 | T71; all drops / splits touching the truth, all target-clip events, a seeded sample of the rest
$PY -c "
import json, random
R = json.load(open('res/oosrisk_final.json')); rng = random.Random(71); sel = []
for r in R:
    tgt = (r['tag'] == 't59c_l_s282' and 3600 <= r['f'] <= 3625) or (r['tag'] == 't59c_l_s282' and 3500 <= r['f'] <= 3540) or (r['tag'] == 't59d_l_s283' and 4845 <= r['f'] <= 4860) or ('s320' in r['tag'] and r['f'] <= 14) or ('s303' in r['tag'] and 'pulsing' in r['tag'] and 155 <= r['f'] <= 166)
    risk = r.get('on_t', 0) >= 30 if r['act'] != 'split' else r.get('rem_t', 0) >= 10
    if tgt or risk: sel.append(r)
rest = [r for r in R if r not in sel]; sel += rng.sample(rest, min(30, len(rest)))
with open('res/oos_draw_list.txt', 'w') as fh:
    for r in sel: fh.write(f\"{r['st']} {r['tag']} {r['f']} oos71 {r['act']} oi {r['oi']} a {r['a']} rem {r.get('rem')} on_truth {r.get('on_t')} rem_on_truth {r.get('rem_t')} crm {r.get('crm')}\n\")
print(len(sel))" >> $L 2>&1
COLS="det_in=$I/ST/main1/C12_S3+S4,det71=$N/t71/out/det71/ST/main1/C12_S3+S4,T70=$N/t70/out/final_T70,T71=$N/t71/out/final_T71" $PY draw71.py res/oos_draw_list.txt draw/oos > logs/draw_oos.log 2>&1 || fail drawoos
echo "drawings done $(date)" >> $L
# videos (original | T70 | T71), never overwrite, decode check
mkdir -p draw/videos
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $N/t70/out/final_T70/$1 out/final_T71/$1 $5 "T70" "T71" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
vid fresh59 t59c_l_s282 3490 3540 draw/videos/twin_s282_3490_3540_T70_vs_T71.mp4
vid fresh59 t59d_l_s283 4830 4870 draw/videos/twin_s283_4830_4870_T70_vs_T71.mp4
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/QP.DONE; echo "DONE $(date)" >> $L

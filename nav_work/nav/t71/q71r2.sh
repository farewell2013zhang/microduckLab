#!/bin/zsh
# t71/q71r2.sh: after q71q1 (no decisions inside). (1) move the T71 files score70 wrote into t70 here, restore the t70 dY dev files;
# false_all T70 T71 + bird; (2) dev r2 = oos71 P71=WSBD=1 (tier B refused when a reliable side shows clear change) + q71d r2; (3) untuned final
# rerun T71b (det71b + q71fb); (4) false_all T71b; (5) per-frame ALLF dumps T70 / T71 / T71b; mktab71; oosrisk; drawings (T70 | T71b);
# videos (original | T70 | T71b). Markers logs/QR2.DONE | logs/QR2.FAIL; log logs/qr2.log.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t71; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs/qr2.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QR2.DONE logs/QR2.FAIL
fail() { echo "FAIL $* $(date)" > logs/QR2.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
chk() { [ $(df -k / | tail -1 | awk '{print int($4/1048576)}') -lt 10 ] && fail "disk < 10 GB"; df -h / | tail -1 >> $L; }
mvt70() { for x in $N/t70/res/sets/*$1*(N); do mv $x res/sets/; done; for x in $N/t70/draw/*$1*(N); do rm -rf draw/$(basename $x); mv $x draw/; done; }
echo "start $(date)" >> $L; chk
until [ -f logs/Q1.DONE ] || [ -f logs/Q1.FAIL ]; do sleep 30; done
[ -f logs/Q1.FAIL ] && fail "Q1 failed"
# ---- (1)
mvt70 T71
for x in $N/t70/res/sets/*devY_devr1_T70*(N); do b=$(basename $x); [ $x -nt res/t70_devY_backup/$b ] && mv $x res/sets/${b/devr1_T70/devr1_T71}; cp -p res/t70_devY_backup/$b $N/t70/res/sets/$b; done
echo "t70 dY dev r1 files restored: $(ls $N/t70/res/sets/*devY_devr1_T70* | wc -l)" >> $L
$PY falseall71.py T70 T71 >> $L 2>&1 || fail falseall1
$PY $N/t69/birdhit69.py $N/t70/res/sets/score61_yard61_T70_C12_S3+S4.json res/sets/score61_yard61_T71_C12_S3+S4.json > res/bird_final.txt 2>&1
# ---- (2) dev r2
export P71="WSBD=1"
V70="SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRM=1,MRG=1,STP=1"
B=$N/t62/out/dev/base; SM=$N/t61e/out/final/sim/main1/C12_S3+S4; X=out/dev/det_r2; rm -rf $X; mkdir -p $X
( IN=$B/tw/main1/C12_S3+S4 OUT=$X/tw LOG71=$X/oos_tw.jsonl $PY oos71.py fresh59 t59a_l_s280 t59b_l_s281 >> $L 2>>logs/oos.err &&
  IN=$B/dP/main1/C12_S3+S4 OUT=$X/dP LOG71=$X/oos_dP.jsonl $PY oos71.py dP t42v_l_s217 t42v_l_s233 >> $L 2>>logs/oos.err ) & a=$!
( IN=$B/dY/main1/C12_S3+S4 OUT=$X/dY LOG71=$X/oos_dY.jsonl $PY oos71.py dY y60c_l_s603 y60f_l_s606 >> $L 2>>logs/oos.err &&
  IN=$SM OUT=$X/simdev LOG71=$X/oos_simdev.jsonl $PY oos71.py sim vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321 >> $L 2>>logs/oos.err ) & b=$!
wait $a || fail oosdevA; wait $b || fail oosdevB
./q71d.sh r2 "$V70" || fail r2; chk
for x in $N/t70/res/sets/*devY_devr2_T70*(N); do b=$(basename $x); mv $x res/sets/${b/devr2_T70/devr2_T71b}; done
[ -d $N/t70/draw/devY_devr2_T70 ] && { rm -rf draw/devY_devr2_T71b; mv $N/t70/draw/devY_devr2_T70 draw/devY_devr2_T71b; }
echo "dev r2 done $(date)" >> $L
# ---- (3) untuned final rerun T71b
TW=(t59c_l_s282 t59d_l_s283); SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
I=$N/t61e/out/final; X=out/det71b; rm -rf $X
for s in fresh59 sim dP yard61; do mkdir -p $X/$s/main1; done
H1=(${SIM[1,32]}); H2=(${SIM[33,-1]})
( IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/fresh59/main1/C12_S3+S4 LOG71=$X/oos_fresh59.jsonl $PY oos71.py fresh59 $TW >> $L 2>>logs/oos.err &&
  IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG71=$X/oos_sim1.jsonl $PY oos71.py sim $H1 >> $L 2>>logs/oos.err &&
  IN=$I/dP/main1/C12_S3+S4 OUT=$X/dP/main1/C12_S3+S4 LOG71=$X/oos_dP.jsonl $PY oos71.py dP t42v_l_s233 >> $L 2>>logs/oos.err ) & a=$!
( IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim/main1/C12_S3+S4 LOG71=$X/oos_sim2.jsonl $PY oos71.py sim $H2 >> $L 2>>logs/oos.err &&
  IN=$I/yard61/main1/C12_S3+S4 OUT=$X/yard61/main1/C12_S3+S4 LOG71=$X/oos_yard61.jsonl $PY oos71.py yard61 $Y >> $L 2>>logs/oos.err ) & b=$!
wait $a || fail oosfA; wait $b || fail oosfB
unset P71
echo "oos r2 final done $(date)" >> $L; chk
DETD=det71b ./q71fb.sh "$V70" T71b || fail finalb; chk
mvt70 T71b
# ---- (4) false_all T71b
REFN=$N/t59/out/sets; DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
T=(${=DOMT[real]}); DOMT[realnodev]="${T:|DEV2}"
VN=T71b; F=out/final_$VN; DX=draw/false_all_T71b
ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/fa/dsc_fresh59_cd_$VN.json 2>>logs/dsc.err || fail fa1
for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
  ALLF=1 DRAWX=$DX VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/fa/dsc_sim_${dom}_$VN.json 2>>logs/dsc.err || fail fa2; done
ALLF=1 DRAWX=$DX OUTD=$F/yard61 $PY $N/t70/score70.py yard61 FA_$VN $Y > logs/score_fa_$VN.log 2>&1 || fail fa3
mvt70 T71b
$PY falseall71.py T70 T71 T71b >> $L 2>&1 || fail falseall2
$PY $N/t69/birdhit69.py $N/t70/res/sets/score61_yard61_T70_C12_S3+S4.json res/sets/score61_yard61_T71_C12_S3+S4.json res/sets/score61_yard61_T71b_C12_S3+S4.json > res/bird_final.txt 2>&1
echo "final r2 + false_all done $(date)" >> $L
# ---- (5) per-frame ALLF dumps, tables, risk, drawings, videos
mkdir -p res/allf
allf() { local VN=$1 F=$2
  ALLF=1 FRJ=res/allf/frj_fresh59_cd_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/fresh59/NEW $F/fresh59 $TW > res/allf/dsc_fresh59_cd_$VN.json 2>>logs/dscp.err || return 1
  for dom in seq held realnodev photo_old photo_gen; do T=(${=DOMT[$dom]})
    ALLF=1 FRJ=res/allf/frj_sim_${dom}_$VN.json VNAME=$VN $PY $N/t70/dsc70.py t59 $REFN/sim/NEW $F/sim $T > res/allf/dsc_sim_${dom}_$VN.json 2>>logs/dscp.err || return 1; done; }
( allf T70 $N/t70/out/final_T70 && allf T71 out/final_T71 ) & a=$!; ( allf T71b out/final_T71b ) & b=$!
wait $a || fail allfA; wait $b || fail allfB
echo "allf done $(date)" >> $L
$PY mktab71.py T70 T71 T71b > logs/mktab71.log 2>&1 || fail mktab
B=$N/t62/out/dev/base
for r in r1 r2; do XD=out/dev/det_$r
  $PY oosrisk71.py res/oosrisk_dev_$r.json fresh59:$XD/oos_tw.jsonl:$B/tw/main1/C12_S3+S4:$XD/tw sim:$XD/oos_simdev.jsonl:$N/t61e/out/final/sim/main1/C12_S3+S4:$XD/simdev \
    dY:$XD/oos_dY.jsonl:$B/dY/main1/C12_S3+S4:$XD/dY dP:$XD/oos_dP.jsonl:$B/dP/main1/C12_S3+S4:$XD/dP > logs/oosrisk_dev_$r.log 2>&1 || echo "risk dev $r failed" >> $L; done
for d in det71 det71b; do X=out/$d
  $PY oosrisk71.py res/oosrisk_final_$d.json fresh59:$X/oos_fresh59.jsonl:$I/fresh59/main1/C12_S3+S4:$X/fresh59/main1/C12_S3+S4 \
    sim:$X/oos_sim1.jsonl:$I/sim/main1/C12_S3+S4:$X/sim/main1/C12_S3+S4 sim:$X/oos_sim2.jsonl:$I/sim/main1/C12_S3+S4:$X/sim/main1/C12_S3+S4 \
    yard61:$X/oos_yard61.jsonl:$I/yard61/main1/C12_S3+S4:$X/yard61/main1/C12_S3+S4 > logs/oosrisk_final_$d.log 2>&1 || fail risk_$d; done
echo "risk done $(date)" >> $L
COLS="T70=$N/t70/out/final_T70,T71b=$N/t71/out/final_T71b" $PY draw71.py res/changed71_list.txt draw > logs/draw_changed.log 2>&1 || fail drawch
$PY -c "
import json, random
R = json.load(open('res/oosrisk_final_det71b.json')); rng = random.Random(71); sel = []
for r in R:
    tgt = (r['tag'] == 't59c_l_s282' and 3500 <= r['f'] <= 3625) or (r['tag'] == 't59d_l_s283' and 4845 <= r['f'] <= 4860) or ('s320' in r['tag'] and r['f'] <= 14) or ('pulsing_s303' in r['tag'] and 155 <= r['f'] <= 166)
    risk = r.get('on_t', 0) >= 30 if r['act'] != 'split' else r.get('rem_t', 0) >= 10
    if tgt or risk: sel.append(r)
rest = [r for r in R if r not in sel]; sel += rng.sample(rest, min(30, len(rest)))
with open('res/oos_draw_list.txt', 'w') as fh:
    for r in sel: fh.write(f\"{r['st']} {r['tag']} {r['f']} oos71 r2 {r['act']} oi {r['oi']} a {r['a']} rem {r.get('rem')} on_truth {r.get('on_t')} rem_on_truth {r.get('rem_t')} crm {r.get('crm')}\n\")
print('oos drawings', len(sel))" >> $L 2>&1
COLS="det_in=$I/ST/main1/C12_S3+S4,det71b=$N/t71/out/det71b/ST/main1/C12_S3+S4,T70=$N/t70/out/final_T70,T71b=$N/t71/out/final_T71b" $PY draw71.py res/oos_draw_list.txt draw/oos > logs/draw_oos.log 2>&1 || fail drawoos
echo "drawings done $(date)" >> $L
mkdir -p draw/videos
vid() { [ -e $5 ] && { echo "video exists $5" >> $L; return 0; }; $PY $N/t66/video61e.py $1 $2 $3 $4 $N/t70/out/final_T70/$1 out/final_T71b/$1 $5 "T70" "T71b" >> $L 2>&1; ffmpeg -v error -i $5 -f null - > logs/ffchk_$(basename $5).txt 2>&1; echo "video $5 decode errors: $(wc -l < logs/ffchk_$(basename $5).txt) codec $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $5)" >> $L; }
vid fresh59 t59c_l_s282 3490 3540 draw/videos/twin_s282_3490_3540_T70_vs_T71b.mp4
vid fresh59 t59d_l_s283 4830 4870 draw/videos/twin_s283_4830_4870_T70_vs_T71b.mp4
chk
echo "DONE $(date)" > logs/QR2.DONE; echo "DONE $(date)" >> $L

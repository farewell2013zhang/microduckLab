#!/bin/zsh
# t42/probe42.sh: offline calibration of the colour-edge motion test: REPLAY (live sidecar, flag MODE probe = no gating) on 6 new-set twin recordings
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t42; rm -f logs/PROBE.DONE
for r in t9nb_l_s37 t9nf1_l_s39 t9nf2_l_s42 t9nf12_l_s37 t9nb_l_s42 t9nf1_l_s37; do
  [ -s chk/probe_$r.jsonl ] && grep -q "trk_live done" logs/chk_probe_$r.log 2>/dev/null && continue
  RP=$r F1=100000 OUTN=probe_$r FXS=45:15:4:1.5:-0.25:3:6:probe ./chk42on.sh
done
echo "DONE $(date)" > logs/PROBE.DONE

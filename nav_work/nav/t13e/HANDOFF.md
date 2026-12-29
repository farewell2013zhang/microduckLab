# T13e handoff: close the sim->twin gap of the motion net by domain randomisation (no twin pixels in training)

Files in nav_work/nav/t13e (PY=~/MicroduckLab/.venvs/vision-sim/bin/python). Twin clips data/twin_t13c_val (1007/1008/1024/1025) only for val/selection;
held-out twin gate recordings t11b s57-62, t9b s46/48/50, t13b s1009 (eval_pr.py).

## Step 1: gap (gap_summary.txt, res/gap_stats.json)
- gap_stats.py: twin brighter (lum 156 vs 88-104), contrast 51 vs 24-41, 27 % clipped pixels, warm cast, plain saturated movers
  (sat .94, dE 87, few inner edges). diag_tx.py: no global photometric transform of twin pictures raises Be7f twinval AP
  (.242 -> .19-.23); brightening sim lowers genval .746 -> .657 (net not exposure-robust).
- diag_miss/diag_fp: twin mover recall similar to sim (.42 vs .36/.52) but background FP 4.5 % vs 0.6-0.9 %, whole surfaces, grows
  with camera rotation per frame (diag_rot.py). diag_reg.py: carried-frame registration residual twin 1.65 px median vs sim 0.46;
  twin camera steps off the pictures ~18 % of the rotation (sd ~1.2 deg at fast turns; datagen 5-7 %). Constant focal / rotation
  scale / time offset errors ruled out. regfix.py (picture-corrected steps, diagnostic only): twin FP 3.9 -> 1.3 %, Be7f twinval .242 -> .369.
## Step 2: randomisation (train_t13e.py = t13c/train_t13c.py + flags; datagen unchanged)
- GEOX: per sample (p GEO_P) shared focal error +-GEO_K, rotation scale +-GEO_R, time offset +-GEO_H frame; per step rotation noise
  sd = a|w| + b (a~U(0,GEO_A), b~U(0,GEO_N deg)), translation x(1+N(0,a)).  AUGX: exposure gain 0.6-1.9 with clipping (p .4),
  saturation x0.5-1.7 (p .4), contrast x0.7-1.5 (p .3). GEN_PER_EPOCH 90 (photo-texture gen scenes, was 45). KD_W 1 to Be7f.
## Step 3: training (run_e.sh, gate_e3.sh; logs/val_e*.log; rule in run_e.sh header)
| variant | sim / gen / t7t / twin val | eligible |
| Be7f | .875/.746/.368/.242 | ref |
| E1 GEOX(.6,.3,.5)+AUGX ep2 / ep3 | .881/.760/.413/.196 ; .884/.750/.362/.304 | yes ; no (t7t -.001) |
| E2 GEOX only ep2 / ep3 | .888/.760/.381/.214 ; .889/.744/.340/.305 | yes ; no |
| E3 mild GEOX(p .3,a .15,b .3)+AUGX ep2 / ep3 | .898/.763/.433/.231 ; .894/.757/.370/.321 | yes ; yes -> PICKED (Et13e3 = last.pt) |
- Et13e1 diag: twin bg FP 3.9 -> 1.1 % but twin recall at argmax .42 -> .26 (strong GEOX makes the net conservative).
- Bias shift skipped (T13c: rule had no solution); B = 0.
## Step 4: gate (res/table_*.txt, res_net/sim_*.json)
| net | twin AP | rec | det % | prec | false blobs/f | seq | held | real | photo_old | photo_gen |
| Be7f | .408 | .232 | 42.8 | .467 | 1.62 | .897 | .869 | .958 | .861 | .749 |
| Et13e2e2 (gated before E3 existed) | .347 | .045 | 11.6 | .462 | .48 | .897 | .884 | .955 | .859 | .725 | FAIL
| **Et13e3** | **.507** | .192 | 36.6 | .536 | .96 | .912 | .901 | .966 | .881 | .769 | **PASS** |
(Ct13g1e2 T13c: .474, photo_gen .724 fail; Bt13a_b10 twin-trained .711.)
## Step 5: replay t9b s37/39/42, h2 F1+A2+c3, Be7f vs Et13e3: see res/replay_table.txt / replay.sh (below).
## State at hand-back: replay subagent still running (writes res/replay_table.txt, replay.sh). §46e and memory written. No other T13e processes.

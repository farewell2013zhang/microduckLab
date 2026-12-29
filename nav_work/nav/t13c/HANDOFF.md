# T13c handoff (motion net: improve on twin pixels without losing photo-texture generality)

## Phase 1 (before the user's change, 2026-12-08 ~12:00-16:40)
- train_t13c.py (built by mk_train13c.py from t13b/train_t13b.py): DEV=mps, TWIN_DIRS, TWIN_PER_EPOCH, held-out val scenes
  (last 6 of datagen_gen / datagen_t7t / datagen_t13c never trained), KD_W (distillation to INIT class softmax on non-twin
  samples), per-epoch checkpoints epN.pt.
- MPS check (mps_check.py): logits max diff 1.1e-4 of 108, grad rel diff 1.1e-5; fwd+bwd 0.19 s vs CPU 1.55 s per batch.
- val_13c.py: moving AP on simval (1140-1149), genval, t7tval, t13cval, twinval (data/twin_t13c_val = symlinks to T13b 1007/1008 clips + new 1024/1025 clips).
  Be7f: simval .875 genval .746 t7tval .368 twinval .414; Bt13a: .807/.666/.301/.673; Be7t2: .895/.789/.470/.326. genval tracks photo_gen (Bt13a .666 vs photo_gen .665).
- Pilot Ct13p1 (Be7f + twin 1001-1006 ~24 % of frames + t7f/t7t/old/gen, MAX_LR 2e-4, 4 ep): .878/.679/.323/.574 -> genval still dropped.
- Twin training recordings 1010-1025 (make_mover13c.py: any non-apartment hue, size x.5-1.6, iWork/t7t textures, lighting via
  new optional body_server mover key "light", v_range / stop_p / stop_s keys; patch_bs.py, backup body_server.py.orig).
  Sliced: data/twin_t13c (1010-1023, 1158 clips) and twin_t13c_val (1024/1025). Raw JPEGs of 1010-1023 deleted; 1024/1025 kept.
- Ct13f1 (twin + KD) was stopped after 3 epochs by the user's change; not evaluated.

## Phase 2 (user 2026-12-08: do NOT train on twin pixels; twin only as held-out evaluation)
- datagen.py patched (patch_dg.py, backup datagen.py.before_t13c): seeds 6000-6199 = twin failure modes from the generator:
  plain solid-colour boxes any hue/size, stops 2-6 s (mover labelled still class 3 once stopped >= 0.6 s, its shadow not
  moving light), tables on thin legs, plain still boxes, hard shadows / sun, glossy floors, plain walls. Other seeds unchanged.
- gen13c.sh: data/datagen_t13c 6000-6099 (2 streams, ~55 s/scene).
- final2.sh: G0 (no KD) and G1 (KD_W 1), 5 epochs each, MPS, no twin; selection rule in its header; then val.
- Gate scripts: eval_pr.py / sum_pr.py (t13c/res; Be7f + Bt13a_b10 per-recording results copied from t13b/res),
  sim_eval13c.py (-> t13c/res_net), trk_r13c.py + score_h13c.py (replay, out/).

## State at hand-back (2026-12-08 ~17:05)
Running (mine, leave them): gen13c.sh PID 17742 (2 datagen streams 17749/17750; 12/100 scenes done, ~45 min left),
final2.sh PID 17843 (waits for "GEN DONE" in gen.out, then trains Ct13g0 then Ct13g1, ~1.5 h each on MPS, then val -> logs/val_g.log,
prints "FINAL2 DONE" in final2.out). Nothing else of T13c runs; twin is free (no twin batch pending). Disk 22 GB free.
Wait with ONE blocking loop:  until grep -q "FINAL2 DONE" t13c/final2.out; do sleep 900; done

## Next commands (from nav_work/nav/t13c, PY=~/MicroduckLab/.venvs/vision-sim/bin/python)
1. Pick variant by the rule in final2.sh header from logs/val_g.log (Be7f row is in the same file).
2. Bias (pre-set, as T13b): for B in 0 0.5 1.0: $PY ../t13b/shift.py NET B NET_bXX (writes models/motion_net); then
   TORCH_THREADS=4 $PY eval_pr.py NET_bXX t13c_l_s1024 t13c_l_s1025 (+ Be7f) ; choose the largest B with false blobs/frame <= half
   Be7f's on 1024/1025 (val recordings; never the eval ones). (Check shift.py writes only to vision-sim/models.)
3. Gate (one at a time): TAGS="t11b_l_s57 t11b_l_s58 t11b_l_s59 t11b_l_s60 t11b_l_s61 t11b_l_s62 t9b_l_s46 t9b_l_s48 t9b_l_s50 t13b_l_s1009"
   TORCH_THREADS=4 $PY eval_pr.py NET ${=TAGS} > logs/eval_NET.log; $PY sum_pr.py Be7f Bt13a_b10 NET -- ${=TAGS} > res/table_NET.txt
   $PY sim_eval13c.py NET seq held real photo_old photo_gen > logs/sim_NET.log  (res_net/sim_NET.json; Be7f in res_net/sim_Be7f.json)
   Gate: twin held-out AP > Be7f (.408) AND sim AP >= Be7f: seq .8969 held .8685 real .9578 photo_old .8608 photo_gen .7486.
4. If pass: replay as t13b/chain2.sh but with trk_r13c.py / score_h13c.py (outputs t13c/out, t13c/frames_*): t9b_l_s37/39/42 for
   Be7f AND the new net (same config E=..., FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py ORACLE=none, SRC_RUNS=t9/runs TRUTH=v).
   Compare visible-wrong % / kept % (t13b/cmp_rp.py shows how). No formal online eval.
5. Write design doc §46c (after §46b in vision-sim/debug/design_055/track_nav_design.md), T13c section in memory
   status-2026-12-06.md, finish this HANDOFF. Kill waiter shells. Final report in Chinese.
Notes: datagen 6000-6199 band and body_server keys are gated (other seeds / movers unchanged). Twin clips data/twin_t13c* are
NOT to be trained on (user); keep for evaluation/val only. Ct13p1, Ct13f1 (partial) are twin-trained pilots - not candidates.

## FINAL (2026-12-08 evening)
FINAL2 done. Rule picked Ct13g1e2 (models/motion_net/Ct13g1e2 = Ct13g1 ep2). Bias: no B meets "<= half Be7f false blobs" -> B=0. Gate: twin AP .474 (> .408) but photo_gen .7242 < .7486 -> FAILED; replay not run. Table res/table_Ct13g1e2.txt, res_net/sim_Ct13g1e2.json. §46c written; memory updated. No processes left.

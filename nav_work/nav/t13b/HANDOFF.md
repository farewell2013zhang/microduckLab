# T13b handoff (twin-pixel training data + local trial)

## Records checked first
- Be7f (§27, 2026-12-05): Bb + 2 epi input channels (epi_cue score + confidence), fine-tuned from Bb 8 epochs on CPU (2.2 h):
  old vision-sim datagen + datagen_gen (T7n general mix, seeds 3000+) + datagen_t7f (seeds 4000-4089: same-colour camouflage,
  still things that look like movers, clutter, slow brightness change); 180 scenes/epoch every 2nd frame; val sim 1140-1149.
  0.80 GMAC, width 16, input 160x90 (portrait), 9 channels. NO twin pixels ever trained.
- "Twin net recall low": §24/§25/§27/§37-39 - Be7f moving-box recall on the twin recordings r8/r9/t8/t9 (t7r/t7t s8/s9)
  21/41/50/46 % (T7v truth), Bb 3-15 %; training frames 92 %. Domain gap: plain boxes (no interior texture), twin rendering.
  Style randomisation (Be7t2/Be7t3, §37-38) helped photo domain but hurt the twin. §28 conclusion: bottleneck = net recall in twin.
- Memory: truth-supervised sim training allowed (learning-no-object-labels); generality: gains must hold on never-trained
  domains (net-generality-goal); evaluate on unseen scenes; CPU/MPS only, ask before GPU.
- NOTE: t7/runs t7r/t7t s8/s9 .jsonl + .truth.npz are gone (cleanup); the canonical twin_roc benchmark cannot be re-run.
  Held-out per-frame eval therefore uses eval-seed recordings t11b s57-62 + t9b s46/48/50 (never used for net training).

## Files
- make_mover.py (mover colour/size/texture), run_t13b.sh, batch_t13b.sh, sync_13b.py, truth_13b.py (per-mover HSV/size)
- twinio.py, conv_train.py -> vision-sim/data/twin_t13b/*.npz, mk_train.py -> train_t13b.py
- eval_pr.py / sum_pr.py (res/), trk_r13b.py + score_h13b.py (replay copies, out/)
Bias choice (pre-set rule: largest shift with false blobs/frame <= half Be7f's on training seeds 1003/1008): +1.0 -> Bt13a_b10
deleted raw JPEG frames of training recordings 1001-1008 (clips kept in vision-sim/data/twin_t13b; re-record by seed)

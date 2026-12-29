# T20 handoff (design 055 §53) - keep-lock-through-turns (part A) + nav drop margin (part B)
Status: DONE 2026-12-11 (design §53). Nothing adopted into h2; DEC/CONF untouched.

## Reconstructed from the stopped first T20 agent (no handoff left, stopped 16:38)
- rp20.sh / trk_r20.py / score_h20.py / sum20.py: offline replay of the 12 tuning recs (vpy_t19, REALSTEP=real, t19/cache_real, TRUTH=v19), out/ sc/.
- c3f (c3 env through trk_r20) = c3r exactly (scores 0 diff, 12/12).
- First part A try: TKD (f20.py TurnKeep: on turn frames only a DOMINANT blob keeps its epi score) arms k1 (TKD=1:n), k2 (TKD=2:n),
  only 8/12 recs done when stopped: k1 vw 13.3 kept 37.6 AW/trk 51.1 (kept better 1/8), k2 13.1/37.3/50.1 (kept 0/8) -> worse on kept, dropped.
  Planned k1c/k1m/k1g/k1cm never ran.
- f20.py FEAT20 offer log, fa20.py (res/offers_c3f.json), ana20.py (where an arm loses on-target frames vs base), why20.py, draw20w.py (t19 copies).
- mover_l_s118..s129.json = mover FILES generated (mover_t20.py) for 12 new online seeds. **No online run was started**: t20/runs does
  not exist. Offline had not passed the rule, and no online run happened.
- run_t20.sh: SHEBANG FIX. From t13a on the run_*.sh copies had a comment above "#!/bin/zsh", so they ran under /bin/sh and
  "env $FOLLOW_ENV" passed only FOLLOW=1: every follow flag (FOLLOW_HEAD, FOLLOW_DROPSAFE, REV2, T4/T5 flags) was OFF in all
  T13a-T18 online runs (checked: t18/runs/log_t18x_l_s112.txt "follow env: FOLLOW=1"). The T18 s112 stairwell fall ran WITHOUT dropsafe.
- Part B Rust: vision-rs/vnav-twin/src/main.rs FOLLOW_DM=M[:FLIP] after the dropsafe filter (backup bak/main.rs.before_t20); binary target_t20.
- score_retreat_8.py fall-time regex: backup score_retreat_8.py.bak here (fix status: see below).

## Phase log
- A1 (ana20 c3r vs trg5): TRG5's kept loss = ACQ chain births that could not collect their 2 strong frames on turn frames
  (lost target not re-acquired after net_lost); trust-earning gating alone (trg5p) is kept-neutral.
- A2: KT flag (kt20.py, trk_r20 KT=S[:TH[:M]]): raw score to chains (turn strong frames count) but a chain needs >= S strong
  frames on slow frames; no ban escape and no trust earning on turn frames; M=1 memory relock on a turn frame not trusted at birth.
  Batch b2.sh (ktoff 0-diff check, kt0 kt1 kt1m kt2) -> res/b2.txt.
- B2 (res/b2.txt; ktoff 0 diffs vs c3f on 2 recs): kt0 (S=0) = trg5p exactly 13.1/40.8/51.8; kt2 = trg5 exactly 11.4/39.5/46.5;
  kt1 12.7/40.1/50.1 (AW better 10/12, kept better 4/12, kept -0.8); kt1m (M=1) same as kt1 (mem_turn never fired).
  ana20 kt0 vs kt1: the remaining kept loss = chain births on turns (re-acquire after net_lost, or first lock).
- Part B Rust rev 2 (main.rs FOLLOW_DM): inside margin M only same-direction in-place turns, walks only if they grow
  clearance, refused > FOLLOW_DS_REFUSE_S with a viewpoint -> viewpoint dropped; FLIP s outside. Built target_t20 (release).
- score_retreat_8.py fall-time fix done in t8 (last row's sim_t; backup t20/score_retreat_8.py.bak).
- B3: KT X=R (chains near the remembered trusted target exempt): kt1x20, kt1x40 -> res/b3.txt.
- bo.sh "SEEDS" "ARMS" = online paired batch (t20b base / t20m +FOLLOW_DM=0.3:1.5), REC=0; mover s112 copied from t18.
- B3: X exemption fired once (memory rarely exists then) -> kt1x20 = kt1x40 = kt1 (kept 40.1, better 4/12). B4: TG (turn-strong at TG x cte counts as slow): kt1g2, kt1g3 -> res/b4.txt
- B4 (res/b4.txt, per-rec + boot res/b4_per.txt): kt1g2 13.0/40.8/51.5; kt1g3 13.0/40.7/50.9 (AW/trk -2.2 CI -4.9..+0.2, better 9/12;
  kept -0.1 CI -1.1..+0.9, worse on 6/12); kt1 AW -3.0 CI -6.3..-0.1 but kept worse 8/12. Gain concentrated in the 3 t9b recs.
  DECISION: part A does NOT pass the offline rule (kept not better on most recs) -> no part A online run.
- Wrong-frame drawings (original|result, v19 truth green): draw/wrong_types_off_kt1g3/ (fresh x2, slide x2, relock x2, switch, inv x2); why_13_off.json from why20.py off c3r kt1g3.
- Online part B (res/online_b.txt, runs/, RUNS.txt; bo.sh "112 118 119 120" "t20b t20m", REC=0): falls 0 vs 0; min drop 0.30 -> 0.40 m
  (+0.11 [-0.02,+0.25]); coverage +4.5 [-4.6,+20.2]; target in view -9.6 [-16.8,-4.4] (worse 4/4). Margin rule barely fired (dm [0,0-6]),
  FLIP 1.5 s held 45-134 turn flips -> blocked target-following turns. NOT adopted. Base t20b s112 did not fall (min 0.28 m) with dropsafe really on.
## Pending user decisions
1. Re-run the h2 online baseline with the fixed script (all T13a-T18 online results had follow flags off).
2. FOLLOW_DM margin-only (FLIP=0, or no reversal only inside the margin) small online test.
3. Part A (KT) not adopted; kt1g3 is the best trade (AW/trk -2.2, kept -0.1, kept worse 6/12).

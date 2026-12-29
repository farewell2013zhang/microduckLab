# T43 colour-edge motion verification of locks: (1) birth verification + (3) lock-life check — rules written BEFORE results (2026-12-17)

## State
- Module t43/emo43.py (EdgeMotion = evidence; EMO = tracker hook), gate t43/gate43.py (after step 1). Flag `EMO=log | spec` in
  t28/trk_r28.py, t31/trk_s31.py, t34/trk_s34.py (patch43.py; backups t43/*_before.py); t34/trk_live34.py last (T42 runs use it).
- T42's fixate42._evidence is a one-frame normal-flow test inside t42/ (not a shared module); T43 builds its own multi-frame test.
- Step 1 = EMO=log replays of twin NEW 12 (rows identical to c3c), ana43.py -> res/meas43_new.md.

## Selection rule (fixed before any measurement result is looked at)
Data: twin NEW 12 only (tuning). Old 12 and vision-sim are check sets, not looked at until the arm is fixed.
1. Frame verdict grid: MF (moving weight share for 'move') in {0.2, 0.3, 0.4} x NMIN (moving pieces) in {2, 3}; CMIN 0.08 and NS 3 fixed.
   Per verdict setting, output-proxy arms: (1) B in {5, 8, 15} frames x KM in {1, 2} x pending in {strict, lean}; (3) T in {15, 30, 45, 75}
   frames x NST in {3, 5, 10}; (1+3) combinations of those.
2. Choose the arm with the lowest rec-mean AW/trk diff among arms with proxy rec-mean fk diff >= -2.0 (margin for the real replay vs the
   <= 3 adoption bound); ties within 0.3 AW -> shorter B, then larger T, then larger MF. If no arm cuts AW by >= 1 point at fk >= -2, the
   best arm is still implemented and evaluated (the adoption rule decides), and the measurement is the main result.
3. Fixed, not tuned: rejected / ended lock -> tracker drop (force_drop) + ban of its world direction (6 deg) AND foot spot (0.3 m, when on the
   floor) for 3 s (a new lock inside a ban is rejected at once: hidden + dropped). Cannot-tell is never evidence of still. Holds untouched.
4. Real replay of the chosen arm on new 12 first; if its fk diff is < -3 (rule bound), one fallback: the next arm by the same rule with proxy
   fk >= -1.0. No further iterations.

## Adoption rule for going online (from the brief; online itself is NOT part of T43)
Twin new 12 AND old 12: rec-mean AW/trk diff CI upper < 0 with a large cut (aim <= -10 on both); fk diff mean >= -3 and CI lower > -5;
vision-sim (t31 5 domains pooled + t34 long, E and S): fk and AW within +-2 (mean). Report qualifies yes/no; do not start twin runs.

## Amendment 1 (2026-12-17 20:05, after the step-1 measurement on the NEW 12 tuning set only; check sets still unseen)
Measurement (res/meas43_new.md): with the first verdict (any single lag firing = move) 80 % of WRONG births show 'move' by 1 s
(right 95 %), W frames move 36 % / on 65 %; the first cost curves cut at most ~9 % of W. Diagnosis (diag43.py): on slow frames the false
'move' on W fires in ONE lag only (306 / 557) and mostly at the long lags, while on-target moves fire in several lags (3168 / 4087 in >= 2);
at fast turns W fires at the 1-frame lag with too few background edges to check the camera compensation. Two verdict options added
(gate43.verdict): LAGREE = number of lags that must agree on 'move' (1 or 2); NBG = minimum background edge samples for a lag to count at
all (0 or 20; fewer -> that lag cannot tell). The selection grid becomes MF {0.2, 0.3, 0.4} x NMIN {2, 3} x LAGREE {1, 2} x NBG {0, 20};
arms (1) B {5, 8, 15} x KM {1, 2} x {strict, lean}, (3) T {15, 30, 45, 75} x NST {3, 5, 10}, (1+3) B {8, 15} x KM x pend x T {30, 45, 75}
x NST {3, 5}. The choice rule itself (lowest rec-mean AW with proxy fk >= -2.0, ties) is unchanged (grid43.py, res/grid43_new.json).

## Chosen arm (grid43, rule applied 2026-12-17 20:40; res/grid43_new.txt)
Verdict MF 0.2, NMIN 3, LAGREE 1, NBG 20; (1) B 8 frames (0.5 s), KM 1, strict pending; (3) T 30 frames (2 s), NST 5 (NST 3 / 5 gave
identical proxy numbers; 5 = more evidence before ending). Proxy new 12: rec-mean AW -2.17 [-3.15,-1.37], fk -1.90, W cut 14.4 %.
Spec: EMO=g:0.2:3:8:1:strict:30:5:3:6:0.3:1:20 (arm em43). The proxy already shows the cut is far below the adoption bar (-10).

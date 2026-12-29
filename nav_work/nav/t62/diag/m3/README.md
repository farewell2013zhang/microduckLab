# diag/m3 (2026-12-28): why the 3 user-asked miss clips are missed (T62 final config, diagnosis only, nothing tuned)
Clips (draw/videos/miss/): sim real vs59rea_hall_wood_window_s321 35-130 (red ball), sim seq vs59seq_carpet_rolling_s300 35-100 (white ball),
yard y61c_l_s603 150-210 (bird). Detector re-run with DUMP=1 (+DUMPX=1: window fit numbers, read-only; outputs bit-identical to m3_sim):
out/sets/m3_sim, m3x_sim, m3_yard; run.sh. Rows miss_m3.py (copy of miss62 + m3 sets), stages stage_m3.py, pf judge pf_sim/.
Tools: bodies.py / wins.py (verify tests + window fits per body on truth), drawb.py / drawy.py (pictures), flowy.py (flow vs bird).

## Counts (moving frames, T62 final)
| clip | moving | hit | raw hit, dropped by pf | body not strict | con53 veto | no evidence | other |
|---|---|---|---|---|---|---|---|
| s321 red ball | 107 | 22 | 42 (S3 35, main 7) | 30 | 8 | 0 | 5 |
| s300 white ball | 84 | 8 | 50 (S3) | 19 | 0 | 7 | 0 |
| y61c bird 140-212 | 38 | 1 | 0 | 10 | 0 | 24 | 3 |

## Sim balls (s300, s321): common cause = the body is never the whole ball
- The camera follows the ball: raw image shift 0.0-0.5 px/frame, rotation 0.6-2.6 deg/frame, translation ~1 mm/frame; after rotation
  compensation the ball moves 1-8 px/frame vs the floor. Evidence exists: W2b contradiction px cover the ball's rims (bodies_s300.jpg,
  bodies_s321.jpg, cyan).
- s300 (white shaded sphere, high contrast dE 165): con px form two clusters (left / right rim; the texture-free middle has none) -> two S1
  half-blobs; bodies are one-side slivers or the top half (73-232 px of a 330-430 px ball). One-sided arc: translation and zoom are
  nearly collinear -> window fit se 45-66 px against g 60-107 px -> z 1.4-4.1 < VZ 5 (wins.py). Top-half body f68: z 13 but grel 19 <
  RFRAC x g = 28 because its ring contains the ball's own lower half (moves with it) -> 'moves with its ring'.
- s321 (red sphere on red-orange wood): S1 regions / bodies join floor stripes (f60 strict body 267 px, 65 on ball; f84 599 px, 261 on
  ball). Strict bodies are floor-dominated -> main object 1 dropped by pf as 'glued to static structure' (maxD 3.3 px), con53 vetoes 8.
- S3 objects on the ball are fragments (s300 23-78 px): pf drops frames as 'pose error' (small fragment matches after ring re-registration)
  and 'no coherent translation' (fragment shape changes, IoU fail) -> object 'kept fraction 20/44' < half -> whole object dropped.
=> One root: no step builds the body from the moving OUTLINE as a whole (smooth shaded sphere = many colour zones; zoneless S2 body =
   con cluster = fragment). Not a flow problem (diag59 flowA: flow follows the ball), not a threshold problem.

## Yard bird (y61c 140-212, plan AN[0]): two different parts
- 142-150 and 162-170 = two hops, 3-4 deg against a static point (~10-14 px). Hit only f149 (S3). 163-170: con px on the bird at 163,
  body not strict / fill failed (bird ~16x6 half px, ~70 px, texture like the background: tex 30-40 vs ring 35).
- 170-206: the bird walks almost straight AWAY (dist 3.44 -> 4.02 m, radial 0.4-0.8 m/s, lateral 0.3-0.4 m/s) -> direction vs the static
  background changes only 0.46-0.9 deg (1-2.5 px) in 2 s; size 69 -> 46 px (outline moves ~1 px). Truth speed 0.5-0.9 m/s marks it
  'moving', but motion cues are at the noise level (ring residual flow 0.5-1.6 px at 1.5-2 deg/frame turns). flowy.py: DIS flow DOES follow
  the bird at lags 1-2 (not a flow smoothing problem). Stage: 'no evidence' 24 of 38.
- 150-162 / 178-190: bird stands still (speed 0) -> not counted moving.
=> hops: small-object body problem (same family as the balls, plus small size); walk-away: from motion nearly unobservable -> needs the
   lock to be HELD by appearance after the hops (appearance-holds-lock), not more detection sensitivity.

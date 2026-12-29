# T35 HANDOFF (design 055, doc §71): object-level hold of stopping targets (edge / position), h2 = c3m3, net Be7f, OFFLINE only
Status: IN PROGRESS (2026-12-16). No GPU, robot, online twin runs, training, sub-agents. PY=~/MicroduckLab/.venvs/vision-sim/bin/python.
`df -h ~` before batches (stop < 8 GB); <= 2 runs in parallel; earlier t* dirs untouched (new files only in t35).

## Step 1 diagnosis (diag35.py, res/diag35_c3c.json, images draw/diag/; c3m3 rows t29/out *_rp_c3c, twin 12 recs)
Lock-end frame j = first non-ON frame after the last ON frame; cause from the row (drop reason / SHOLD hold ended / still tracking but
off target). Weighted by the lost visible still<3s frames of the stop. Camera turn median 2.0 deg/frame (p75 5.1) -> 'fast' = > 5.
| class | cause | events | lost frames | share |
|---|---|---|---|---|
| A locked at stop (815 lost = 4.1 %) | net_lost, no SHOLD hold started | 20 | 372 | 46 % |
| | SHOLD VH hold ended (mostly after 1-6 hold frames: LLR < 0.5 on the camera-carried mask / mask left picture) | 19 | 227 | 28 % |
| | slide (same lock, moved off target) | 28 | 110 | 14 % |
| | untrusted drop | 6 | 64 | 8 % |
| | other (hold started on wrong place, net_still, hold off target, relock elsewhere) | 12 | 40 | 5 % |
| | flags: fast turn at the end 37 % of lost frames, out of view in between 8 % | | | |
| B lost 0.2-1 s before the stop (487 lost = 2.4 %) | slide (lock moved to another thing while the target slowed) | 17 | 290 | 59 % |
| | net_lost (no hold: VH needs |vel| <= 3 px/frame; slowing targets are faster) | 9 | 160 | 33 % |
| | untrusted drop | 2 | 34 | 7 % |
| | flags: fast turn 54 %, out of view in between 30 % | | | |
| C 1-3 s before (0.9 %) | slide 45 %, net_lost 28 %, hold ended 21 %; out of view in between 99 % | | | |
Why no VH hold at net_lost (A): VH needs |trk.vel| <= 3 px/frame; during head turns (4-8 deg/frame) the image speed is large; several
locks were tiny boxes (half 1-7 px) on plain faces with no corner points (ntg 0). Examples: draw/diag/A_drop_net_lost_t9f2_l_s42_f8440_lost44.jpg
(plain orange box on a contrasting floor, thin lock box, net blob gone -> nothing held), A_hold_end_t9b_l_s39_f7198_lost36.jpg (target fills the
picture, hold ends after 4 frames), B_slide_t9f2_l_s39_f2644_lost39.jpg, B_slide_t9f1_l_s42_f1529_lost37.jpg.
=> An object-level hold can address A net_lost + hold_end (~74 % of A = ~600 frames = 3.0 % of visible) and B net_lost (~160 = 0.8 %);
slides (A 14 %, B 59 %) are NOT addressed by this design (they are a slide / switch problem, not a lost-blob problem).

## Design (written before any arm result) - eh35.py, hooks in trk_r35.py / trk_s35.py (made by mk35.py from t34 trk_r34 / trk_s34, SMEM off)
EH=e:TAU[:G] | p[:G]; with EH on the SHOLD VH hold is switched off and replaced (all else of c3m3 unchanged). Off = c3m3 rows.
- Template: every REAL tracker frame of a TRUSTED lock (earned motion evidence: TRUST strong epi frame; with MEARN memory relocks too) keeps
  its full-res object mask + grey frame + appearance table (TR.last_tr) + image velocity after the camera step (EMA of the mask-box centre
  residual vs the camera-carried previous centre, clipped 40 px/frame).
- Start: the last real frame was such a trusted lock and now the tracker is not tracking; drop not net_still (3 s rule) / switched / untrusted.
  Any image speed (VH needed <= 3 px/frame).
- Prediction each frame: camera homography Hm (floor plane) of the last centre + velocity, velocity x0.85 per frame (decays to 0).
- e (edge match): 2-channel Sobel (gx, gy) of the last good frame inside the mask dilated 2 px (outline + inner edges) at pyramid level
  L in {1,2,4,8} (mask box <= 1600 px at L, R/L <= 8); masked TM_CCOEFF_NORMED in a ROI around the prediction, radius R = 20 + 0.15 |camera
  shift| + 0.5 |v| px; scales {1/1.06, 1, 1.06}. Accept: peak >= TAU and not on the ROI border (border = moved further than predicted).
  Accepted -> mask / centre / template move to the match (template refreshed every frame).
- p (position only): no matching; mask carried to the prediction (= VH generalised: any speed, velocity decay, any non-still drop).
- Both: on net frames the moved mask must not look against the target (appearance LLR >= HS = 0.5 as VH, when a table exists).
- 3 s still rule: e: residual vs camera-only carried centre <= max(3 px, L) at scale 1 -> still += 1, otherwise (moved / grew / shrank)
  still = 0; p: every frame still. Count starts at the tracker's still_frames at the lock end; end at 45. Cap 150 frames.
  Other ends: mask box > 50 % out of picture; the tracker locks anything (hand-back; the held mask is written into TR.mem every frame so the
  SHOLD memory relock finds the returning net blob at the held place, MEARN trust rules unchanged); match / LLR failure.
- Output while holding: st 'track', (u, v) = held mask centroid, half of the lock, tr + ['eh'].
- G (no-fresh-lock guard, T14 lesson, separate switch): after a hold ends by FAILED match / LLR, for G frames net components with centre
  within 2 x max(half, 40, box half-size) px of the last held centre and not overlapping the held mask (dilated 15 px) are removed from the
  tracker's net mask (no fresh / chain lock there; memory relock still possible).
- Cost target <= ~3 ms/frame on the E-core proxy (unit test M1 P-core: big template 1.7 ms, small 4.4 ms before the R/L <= 8 cap).

## Design changes from the 2-4 rec quick look (code sanity / design, twin only, BEFORE the grid; sim and long not looked at)
- QL1 (E6 / P on t9f2_l_s42 + t9b_l_s39; template refreshed every frame): A-class lost recovered E6 +6 %, P +21 %; EH frames E6 407 =
  146 ON / 155 visible-wrong / 106 target not visible; P 449 = 143 / 53 / 253. Cause: the match scale flipped 0.94 <-> 1.06 every frame and
  the refreshed template drifted. -> FIX 1: always match the ANCHOR template (last real trusted lock frame; no refresh = no drift); scale
  kept unless another scale is better by EHSM = 0.03.
- QL2 (anchor): E45 recovered +18.6 % of A lost, P +20.6 %; still ~125 visible-wrong frames. Images (draw/qE6_ehwrong_*, qD_ehwrong_*): the
  held thing was ALREADY a wrong c3m3 lock (floor tile, blue ball next to the target plate, orange panel) that had earned TRUST -> the hold
  prolongs wrong locks (§62 lesson). -> FIX 2 (EHD): the lock must also have TRAVELLED >= EHD px after the camera step since its first
  trusted frame (start centre carried by Hm every frame). On 4 recs (qD, E45): EHD 0: 349 ON / 131 vis-wrong / 178 not visible;
  EHD 10: 217/131/114; EHD 20: 179/16/63; EHD 30: 154/11/34; EHD 80: 118/2/9. Cost of 20: half the good hold frames (e.g. t9f2_l_s42 f8440,
  travel 6.5 px, 80 ON frames), so both EHD 0 and 20 are arms.
- Cost (P-core, qD): EH 0.11 ms/frame mean (all frames), hold frames 1.9 ms mean / 2.5 p95 / 3.9 max.

## Arms + rule (FIXED here, before any grid result)
Arms: P20 = EH=p EHD=20 | P20g = EH=p:15 EHD=20 | E45 = EH=e:0.45 EHD=20 | E6 = EH=e:0.6 EHD=20 | E45n = EH=e:0.45 EHD=0 |
E45g = EH=e:0.45:15 EHD=20 (G = 15 frames = 1 s guard).
Twin 12 tuning recs (rp35.sh, base c3c = c3m3 rows t29/sc) -> sim 5 held-out domains E and S (run35.sh, base t31/sc c3m3) + long 24 x 60 s
(t34 simlong, NETCACHE t34/cache_long, base t34/sc c3m3). Sim runs for every arm passing the twin part; if none passes, the 2 best by twin kept3.
Adopt-candidate: twin kept3 diff CI lower > 0 AND twin AW/trk diff CI upper < +1; AND every sim domain (5 + long; E and S) kept3 CI lower > -2
and AW CI upper < +2. BEST = largest twin kept3 gain among passing arms (pick35.py).
Also: stop35.py table (recovered share of the 4.1 % / 2.4 %), behaviour proxies (fin35: tracking %, first lock, relock), wrong-hold
frames (ehq35.py: EH frames with the target visible but not ON / not visible), E-core cost (taskpolicy -b, T['eh'], t9f2_l_s42 full),
images (draw35.py: lost / ehwrong / gain).
Files: eh35.py, mk35.py -> trk_r35.py / trk_s35.py / sc35.py / score_h35.py, rp35.sh, run35.sh, fin35.py, pick35.py, stop35.py, ehq35.py,
draw35.py, diag35.py, q35.sh (log logs/q35.out, marker logs/Q35.DONE | Q35.FAIL).

## Phase log
- 16:12 gate: trk_r35 EH off vs t29 c3c t9b_l_s37 10597 rows 0 diffs (res/gate_twin.txt). Sim gates (5 domains + long, E and S) in the queue.
- 16:15-16:40 quick looks QL1 / QL2 / qD (above); quick-look rows deleted.
- 16:24 q35.sh started (nohup, logs/q35.out). 16:25 SIM GATES OK 12/12 0 diffs (res/gates35.txt: 5 domains + long, first seq, E and S vs c3m3 rows). Twin arms running (2 lanes).
- 16:55 ROUND 1 twin (replace arms, VH off): ALL FAIL the twin part, kept3 goes DOWN (twin kept3 d [CI] / AW d [CI]):
  P20 -0.80 [-1.92,+0.27] / +0.16 [-0.59,+0.92]; P20g -0.88 / +0.06; E45 -3.02 [-4.97,-1.12] / -2.26 [-3.70,-0.63]; E6 -3.10 / -2.41;
  E45n -2.76 [-4.40,-1.07] / -2.39; E45g -1.91 [-3.62,-0.32] / -1.39. (E arms: AW down, kept3 down.)
  Cause (E45n vs c3m3, still<3s visible frames that differ): 329 base-ON frames are VH-hold frames where EH is not holding (EH ended:
  of 354 starts 183 match failures, 75 out, 49 LLR) vs 115 frames gained by EH. The blind VH hold is RIGHT for truly stopped targets and the
  edge match fails often (fast turns, big near targets, outline background changes) -> replacing VH loses more than it gains. EHD=20 also
  removes VH holds of locks with little travel. Wrong-hold frames: E45 552 EH frames = 277 ON / 18 vis-wrong / 257 target not visible;
  P20 2255 = 622 / 198 / 1435. Queue stopped after the twin part (sim P20/P20g partial rows deleted).
- ROUND 2 (design fix, decided from round 1 only; rule unchanged): EH is ADDITIVE. EHV=1: VH kept, VH frames exactly c3m3; EH only at lock
  ends where VH does not start. EHV=2: + EH takes over when a VH hold ends early (budget left), anchored on the last real lock, from the VH
  mask place. Check: t9b_l_s39 3000 frames EHV=2: 7 differing frames, 0 of them base VH frames.
  Arms (fixed before round-2 results): PA = EH=p EHV=1 EHD=0 | PAd = EH=p EHV=1 EHD=20 | EA = EH=e:0.45 EHV=1 EHD=0 | EV = EH=e:0.45 EHV=2
  EHD=0 | EVd = EV + EHD=20 | EVg = EH=e:0.45:15 EHV=2 EHD=0 | EV6 = EH=e:0.6 EHV=2 EHD=0. Same rule; final pick over all 13 arms.
  Queue q35b.sh (log logs/q35b.out, marker logs/Q35B.DONE | Q35B.FAIL); gates file exists -> skipped.
- 17:38 ROUND 2 twin (additive): kept3 d [CI] n+ | AW d [CI] | EH frames ON / vis-wrong / not visible | A-class lost recovered
  PA +1.74 [+0.85,+2.77] 12/12 | +2.03 [+1.17,+3.11] | 286/156/1014 | +12.4 %   (fails AW)
  PAd +1.29 [+0.63,+2.19] 12/12 | +1.92 [+1.31,+2.58] | 215/156/842 | +7.0 %   (fails AW)
  EA +0.78 [+0.30,+1.35] 8/12 | +0.47 [-0.17,+1.16] | 150/27/307 | +7.7 %   (fails AW hi)
  EV +1.04 [+0.29,+1.95] 8/12 | +0.39 [-0.55,+1.28] | 195/21/331 | +11.0 %  (fails AW hi)
  EVd +0.69 [+0.17,+1.46] 8/12 | +0.17 [-0.51,+0.87] | 105/11/158 | +5.6 %  (PASSES twin part)
  EVg +0.87 [+0.04,+1.85] 7/12 | +0.25 [-0.61,+1.09] | 195/20/331 | +11.0 % (fails AW hi; guard almost never acts)
  EV6 +0.73 [+0.22,+1.50] 8/12 | +0.50 [-0.29,+1.24] | 114/19/282 | +6.4 %  (fails AW hi)
  -> sim arms: EVd (q35b S2 running).
- 18:06 Q35B DONE. res/pick35.txt: ONLY EVd PASSES (BEST EVd): twin kept3 +0.69 [+0.17,+1.46] 8/12, AW +0.17 [-0.51,+0.87]; kept +0.67
  [+0.14,+1.40]; vw -0.16. Sim (res/fin35_EVd.txt) every domain within the rule; worst kept3 lo 0.00; largest AW: long E +0.65 [+0.02,+1.64]
  (vw +0.69 [-0.01,+2.23]); ALL sim 5 dom E kept3 +0.08 [+0.02,+0.15], S +0.11 [+0.03,+0.21]; long S ~0.
  Proxies: twin trk 15.1 -> 15.4 %, first lock / first ON unchanged, relock 3.60 -> 3.63 s (848 -> 840); long E trk 28.2 -> 28.7, relock p90
  9.89 -> 10.46 s.
  stop35 (res/stop35_EVd.txt): A locked-at-stop lost 4.05 -> 3.83 % of visible (recovered 5.6 % of it); B 2.42 -> 2.42 (0 %); >10 s +1 %.
  Wrong-hold frames (ehq35, twin): EVd 274 EH frames = 105 ON / 11 visible-wrong / 158 target not visible (154 wrong); EV 547 = 195/21/331.
  E-core (res/time35.txt, t9f2_l_s42 10272 frames): tracker+trust 13.64 -> 14.62 ms/frame; EH mean 0.40 / p95 2.77 ms; in hold frames (46)
  mean 8.3 / p95 13.9 / max 18.2 ms (robot x2.5-3: hold frames ~20-40 ms in Python -> Rust / smaller EHA needed before any robot use).
  Images draw/EVd_{lost,ehwrong,gain}_* (res/draw35_EVd.txt). Cleanup: twin rows of all arms except EVd deleted, sim rows deleted, chk/ tex/ gone.
- 18:15 design doc §71 written; no processes left. DONE.

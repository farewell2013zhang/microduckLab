# T52 dev report (INTERIM, 2026-12-20, second agent; dev V1 still running at hand-off, dev V2 NOT run)

## Method
- V1 (ex52.py / seg52.py, frozen copy, used by qp1.sh + dev V1): "explain the video" layer on T51 objects. Hypothesis outlines (T51 bodies,
  carried outline, short-lag motion-evidence components, graph cuts on colour superpixels, refits, zone snaps) scored by a layered
  photometric energy over 12 lags (static per-pixel nuisance-gain background, own smooth field for H, occlusion by H moved, behind
  consistency, boundary term); best = smallest candidate within Occam tolerance of the best gain; anchor = max-gain seed frame; carry +-1.
- V2 (ex52b.py / seg52b.py / probe52b.py / dev52b.py; V1 files untouched):
  1. FACE JOIN: an adjacent colour zone joins when its own motion beats static and its own field AGREES with the outline's field along the
     common edge on >= 60 % of short lags (|L| <= 4; median |diff|/sigma < 2): faces of one body share their edge points, an occluding
     background edge does not. Applied to seeds and to the 2 best candidates.
  2. SPILL PRUNING by the energy: border parts (outline & one colour zone, connected, < half) are dropped while the outline without them
     explains the video as well: gain(H - part) >= gain(H) - 0.05 x |part| (2 rounds, <= 10 parts).
  3. STATIC VETO (requirement 3): per superpixel own-minus-static photometric cost, judged WITHOUT lags where the pixel's static position
     is hidden by the tracked object's own outline at that frame (occ from already accepted frames); textured px of own-explained (+1) vs
     static-explained (-1) superpixels: veto if +1 < 30 px or +1 share < 0.5.
  4. best = max gain among pruned outlines (Occam rule removed); carry: own motion unknown at a lag -> mirrored from the opposite lag;
     candidates must lie >= 50 % within the predicted outline dilated 15 px; gap fill OFF (stale outlines spilled 1949 / 2845 px).
  Tried and rejected inside the iteration: superpixel peeling by own-vs-static verdict (V2a-c): on the TRUTH outline ~1/3 of border
  superpixels are 'static as good' (aperture edges, textureless faces), so peeling ate the box (IoU 0.05-0.2).

## T47 baseline on the same windows (t52/rescore47/dev47.py, same per-frame rules as dev52)
| set | false frames | spill frames (blob-frames) | found |
|---|---|---|---|
| dev windows (MISS 38 / FOUND 16 / NEG 55 / CLIP 2 / ERR 4), unique | 0 | 13 (FOUND 13 / 15, ERR 4 / 6, overlap) | FOUND 16/16, MISS 0/38 (by construction), CLIP 1/2 |
| s233 2280-2380 | 0 | 0 | not detected (0 hit frames) |
| s218 6250-6300 (b218) | 0 | 0 | 0 hits (28/51 frames have T47 output) |
| s217 7440-7500 (b217) | 0 | 4 (7479, 7481-7483) | 31 hit frames, IoU med 0.55 |
| clip s218 2612-2678 (c1) | 0 | 0 | 36 hit frames, IoU med 0.79 |
| clip s218 7278-7353 (c2, no mover) | 0 | 0 | 0 |

## Probes V1 (qp1, logs/p_*.txt; probe scorer: FALSE = outline < 10 % on truth+8 px, LEAK = blob >= 30 px outside truth+3 px)
| window | MISS | FALSE | LEAK | IoU med | ms/frame | vs T47 |
|---|---|---|---|---|---|---|
| rug1 s233 2280-2380 | 25 | 4 (2367-2370) | 33 | 0.482 | 2381 | WORSE (T47 0 / 0) |
| c1_1 s218 2612-2678 | 0 | 40 | 27 | 0.186 | 4088 | WORSE (T47 0 / 0) |
| c2_1 s218 7278-7353 | 0 | 0 | 0 | - | 489 | equal |
| b218_1 s218 6250-6300 | 0 | 0 | 28 | 0.784 | 3656 | WORSE spills |
| b217_1 s217 7440-7500 | 2 | 0 | 24 | 0.614 | 7665 | WORSE spills (T47 4) |
c1_1 FALSE frames start at 2612 (mover still, sp 0.00, outline off the truth: carried cut / evbig on background, gain 125-2106).
V1 fails rule 2 already on the probes (false + spill frames above T47): recall does not count for V1.

## Probe V2 interim (s233 must-pass case only; t2d = 2340-2370, t2e = 2340-2380 with mirror-warp + no gap fill)
| t2e 2340-2380 | MISS 4 | FALSE 4 (2367-2370) | LEAK 16 | IoU med 0.895 | 5421 ms/frame |
FALSE 2367-2370: after the box leaves on the right the carried outline lands on the grey wall/pillar (12198 px, gain 197-292, +1 share
0.70-0.83 even with track occlusion) while the camera yaw reverses (+17 -> -26 deg/s); the static model does not explain those wall edges.
KEEPD (t2f, 2355-2380) cut the outline growth but not the false frames (3 left) and the window-dependent anchor moved to 2357 (IoU 0.2-0.4).

## User requirements (s233), V1 -> V2 interim (t2e; logs/m_rug1_2357_2366.txt, logs/m_t2e_2357_2366.txt)
| req | V1 | V2 interim | met? |
|---|---|---|---|
| 1. spin 2357-2360: every box edge, outline found | IoU 0.10 each frame (one face only, outline ~1900 of 17900 px) | IoU 0.98 / 0.96 / 0.94 / 0.95, recall 1.00, leaks 121-524 px, edges |d| <= 2 px | V2: outline YES; leak-free NO (leak px 121-524) |
| 2. exit 2361-2366: rear edge + top/bottom followed to the right border | IoU 0.12/0.05/0.25/0.48/0.18/0.07, leaks 540-6308 px, rear edge lost (inf) | 2361 0.97, 2362 MISS, 2363 0.94, 2364 0.71 (rear |dx| 12, bottom 24), 2365 0.83 (rear 4, top 5, bottom 7, border reach 1.00), 2366 MISS | V2: PARTLY (4/6 frames edges within 5 px and border reach 1.00; 2 misses) |
| 3. re-check vs trajectory + occlusion consistency, no contradiction | FALSE 2367-2370 (outline on still background) | behind residual per px 0.05-0.17 on 2356-2365; FALSE 2367-2370 still there | NO (false frames after exit) |
| 4. hypotheses chosen by explanation, no shared-edge removal | rug bodies gain -11..-39 (rejected) | same; box chosen through carr/cut hypotheses, rug never chosen | YES |

## Dev bar (priority order) side by side
| criterion | T47 | V1 | V2 |
|---|---|---|---|
| false frames | 0 | RUNNING (dev V1 in qp1 at hand-off) | NOT RUN |
| spill frames | 13 unique (15 blob-frames) | RUNNING | NOT RUN |
| found segments | FOUND 16/16 + MISS 0/38 | RUNNING | NOT RUN |

## Failure causes
- V1 false + spill: Occam rule picked one face (shrink) or larger regions absorbing occlusion zones; gap fill and static-fallback warp kept
  stale outlines; carry continued on still background after the box left (gain 260 there).
- V2 false 2367-2370: no 'object left the view' stop: the mirrored own motion still leaves a sliver of the predicted outline in view and the
  cut grows onto the wall within the 15 px band; the static model's failure on the wall under reversing yaw gives that wall a positive gain.
- V2 misses 2362 / 2366: ct/miss frames are no longer gap-filled (by design: a miss is cheaper than a spill).
- Speed: V2 3.5-6.1 s/frame on object frames (energy ~0.18 s per hypothesis; pruning adds up to 20 energies per frame).

# V2 FINAL (2026-12-20, fourth agent; qp2 finished: logs/QP2.DONE; code NOT changed, held-out s233 outside 2280-2380 NOT run, nothing frozen)
V2 = ex52b.py / seg52b.py with defaults (left-view stop VIEWF 0.25, own-overlap >= 0.5, near+chroma rim peel, anchor cap 1.5x seed, growth cap 1.35x). dev V1 stopped as disqualified.

## Dev bar V2 next to T47 (priority order: false, spill, found; logs/d_V2.log, 1939 ms/frame)
| criterion | T47 | V2 | verdict |
|---|---|---|---|
| 1. false frames | 0 (all sets) | MISS windows 3 false-frame windows, FOUND 1, CLIP 2612-2678 5 false frames (2613-2618 area), NEG 0/55 | WORSE (T47 0) |
| 2. spill (leak blob-frames, blob >= 30 px) | 13 unique (FOUND 13, ERR 4) | MISS 14/38 windows 170 blob-frames, FOUND 14/16 windows 164, CLIP 1/2 52, ERR 2/4 58, NEG 0 | MUCH WORSE |
| 3. found segments | FOUND 16/16, MISS 0/38 (by construction) | FOUND 15/16, MISS 16/38 detected (new finds, but with false frames) | recall gain does not count (rule 2) |
| 4. IoU (hit frames) | probes: c1 0.79, b217 0.55 | median 0.691 (n 388); CLIP 0.709 | mixed |
V2 fails the first priority (false) and the second (spill): NOT adopted. T47 stays.

## 5-probe table (V2 defaults, logs/qp2_p.out) vs T47
| window | frames | MISS | FALSE | LEAK frames | IoU med | ms/frame | T47 false / spill |
|---|---|---|---|---|---|---|---|
| rug2 s233 2280-2380 | 101 | 39 | 0 | 16 | 0.828 (n 25) | 2419 | 0 / 0 (finds nothing) |
| c1_2 s218 2612-2678 | 67 | 6 | 23 | 20 | 0.709 (n 31) | 3526 | 0 / 0 |
| c2_2 s218 7278-7353 (no mover) | 76 | 0 | 0 | 0 | - | 381 | 0 / 0 |
| b218_2 s218 6250-6300 | 51 | 3 | 0 | 25 | 0.867 (n 9) | 3647 | 0 / 0 |
| b217_2 s217 7440-7500 | 61 | 7 | 0 | 11 | 0.667 (n 43) | 5236 | 0 / 4 |
Probes: false 23 frames (all c1) vs T47 0; spill 72 frames vs T47 4 (b217 improved 24 -> 11 vs V1 but still above T47 4).

## User requirements 1-4 (s233; logs/m_rug2_2357_2366.txt, m_rug2_2340_2370.txt, m_rug1_2340_2370.txt = V1 for comparison)
| req | result V2 | met |
|---|---|---|
| 1. spin 2357-2360 every box edge + outline | rug2 2357-2360: MISS all 4 (truth 17.3-18.0k px, outline 0); leaks 0. Carry lost after 2354 (IoU 0.31 at 2354); 2349, 2350, 2352, 2353, 2355-2356 MISS too | NO (no outline; leak-free only because nothing is drawn) |
| 2. exit 2361-2366 rear edge + top/bottom to the right border | 2361-2366 all 6 MISS (V1: IoU 0.05-0.48 with 540-6308 px leaks) | NO |
| 3. no contradiction after exit (no false) | 2367-2370: no outline, 0 false (V1: 4 false frames, 5.3k-12.1k px) | YES |
| 4. chosen by explanation, no shared-edge removal | rug never chosen; box found 2323-2354 by carr/cut hypotheses, 2340-2345 IoU 0.84-0.97 | YES |
Mid-window 2340-2348: IoU 0.94, 0.97, 0.89, 0.91, 0.90, 0.84, 0.56, 0.69, 0.52; leaks 34-780 px at 2340-2347.
Net effect of the V2 caps: s233 false 4 -> 0 and leaks 33 -> 16 frames, but recall at the key frames (spin + exit) gone, so req 1-2 fail by misses instead of by spill.

## Causes of failure
Probed (from handoff + logs):
- s233 carry loss after ~2351: BOTH the growth cap (GROW 1.35) and the nearest-colour rim peel (ablations t3g/t3h/t3i/t3j); the mean peel keeps the carry but brings c1 false frames back. Trade-off, no setting passes both.
- c1 false frames (23; 2613-2618 start still mover, off-truth carried cut / evbig on background; peel setting dependent) and c1 spill: floor patch + moving shadow at box base (2644-2660, 270-990 px) and band left of the still box during 150 deg/s spin (2629-2635); own-minus-static is clearly negative there (-0.2..-0.7) because the static model fails on textured c1 floor (static residual 0.23-0.38 vs 0.07-0.21 on s233): neither energy test nor covered/revealed test can cut it.
- s233 spill remnants: light floor stripe at box lower-left corner (2358-2360), 3 px light wall strip along pillar edge (2365).
- dev spill (MISS/FOUND windows 14/38, 14/16): s217 332, 3945 (28059 px), 5296, 7299, 8147, 8761, 159-160 (5.9-7.4k px) and others: same class (floor/wall zones next to a moving or frame-filling box); ERR s218 6250 (4218 px) in b218_2.
NOT probed (hypotheses only): per-case causes of the individual dev windows above (not drawn/analysed one by one); 3945 28059 px blob; whether the dev MISS false windows (3) share the c1 cause; the B217 7481-7483 spill (T47 also has it); speed (1.9-5.2 s/frame) unrelated to quality.

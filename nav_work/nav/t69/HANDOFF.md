# t69 HANDOFF (T69 tex69 texture-statistics regions in the hold / re-acquisition, design 055 §119), 2026-12-29 - FINISHED (see res/t69.md)
Handed back at ~125k context. Baseline T66c (t66/out/final_T66c). Everything seeded (palette k-means seed 4321; bg66 seeds unchanged).

## Built
- tex69.py: texture-statistics segmentation.
  * Features: per-clip Lab palette (KP=20, seeded) and gradient bins (flat / 6 orientations x weak, strong; thresholds from the frame's noise sigma).
    Window histograms at s = 1, 2, 4, 8 (box filters on one-hot channels). Descriptor = sqrt-histogram; distance = Hellinger.
  * Pieces = 8-connected palette components (the "fragments"). Per piece, stationary scale = smallest s whose window descriptor matches
    the next scale within the piece's own per-px spread.
  * Region state = sums over px (W, S1, S2, intrinsic within-piece variance SI, effective samples NEF = area / window area).
  * Merging runs in vectorised rounds; each region merges at most once per round with its best admissible neighbour. Merge test:
    + two-sample test: D(A, B) <= KM=3 x sqrt(nuA^2 / NEF_A + nuB^2 / NEF_B), where nu = intrinsic spread with floor fl0 = 25th percentile
      of the piece spreads (frame's uniform-surface noise);
    + mixed test: merged spread <= KG=1.5 x merged intrinsic spread;
    + small vs large (w < 0.1): the small region is compared with the large region's px in a 3 px ring around it;
    + temporal: optional prev labels (rotation-warped) decide uncertain merges/splits (ratio 0.67-1.5);
    + pieces < 6 px are attached to the most similar neighbour.
  * snap(): union of regions lying >= 50 % inside the dilated held mask. It never grows; if < 50 % is left, the mask is unchanged.
  * cover_reveal(): band px around the object are classed object-like vs background-like (s=2 window statistics) in g and in the
    rotation-warped k; the switch rate is compared with a far background band (noise baseline) -> 'moving' / 'unknown'.
  * Item 5 (wings, periodic relative motion) is NOT implemented beyond snap's union of inside regions.
- mk_hold69.py builds hold69.py from t68/hold68.py (string patches). New flags, all default off (= hold68):
  * TXS: snap of output masks (held and re-acquired), crop segmentation;
  * RQX: re-acquisition candidates = tex69 regions of the search window (holes filled). Colour cost = region s0 statistics vs the stored
    model (anchor + last 6 confirmed frames) in units of max(KM x the model's own frame-to-frame spread, sampling floor). Accept cc <= 1;
  * RQO: light2 must say 'object'; RQSAT: refuse the satellite line below a confirmed object (sat_geom);
  * STS: T65 ST 'light' -> unknown when the object moved < its own size in the last 8 frames;
  * CRV: cover/reveal as motion evidence for slow objects (lag CRL=3, every CRN=2 held frames, not when light2 = light).
  * T69 variant = SHO=1,RQ=1,RQT=1.5,TXS=1,RQX=1,RQO=1,RQSAT=1,STS=1,CRV=1. T69n = the same with RQX=0 (attribution).
- Tools: probe69.py (sheets: original | colour pieces | tex69 | tex69+prev, plus a x4 zoom with the truth outline), q69d.sh (dev),
  q69f.sh (final, plus the T69 step timings), q69q1.sh (queue), score69 / rqchk69 / rqsum69 / drawrq69 / mktab69 (t68 copies pointed at t69),
  birdhit69.py (bird 170-206 hits from the score dumps).

## Probe findings so far (draw/probe/p3, p5, p6; logs/probe_p*.log)
- p3 (spread-based threshold): chaining. The region spread grows with every merge, so one region swallowed the frame. The "mixed" test
  can never trigger when the threshold uses the same spread. Fixed by the intrinsic spread + two-sample test (p5/p6).
- p6 y61c 170: the bird is its own region (purity 0.87, 63 % of the truth; the rest is its dark underside). The grass below is ONE region,
  and the dark band / pot are separate. 2641 colour pieces -> 159 regions.
  * Tiles: one region per tile (grout lines separate them), some shading splits and leftover specks.
  * Far grass behind is partly fragmented.
- y61h 740 is a bad probe frame (animal hidden in the plant). p7 adds y61b 326, y61h 745, s321 60, s9100 61.
- s321 90 has no ball in view. Boxes and tiles are segmented cleanly.
- Smoke (T69, y61c alone): bird 170-206 = 18 of 22 (T68a 8, T66c 0). Re-acquired at 152, 159 and 167; the 167 chain is held to 200 and ends on
  'static after stop'; 202-205 are missed. STS fired 8x; CRV gave 'moving' 16 of 17 calls (check that this is not too permissive).

## Queue 1 (q69q1.sh, started 21:33; markers logs/Q1.DONE | logs/Q1.FAIL; log logs/q1.log)
Order: probe p7 -> dev r0 / r1 (T69) / r1n -> final T69 / T69n -> mktab69 (T68a T69 T69n; T68a artifacts copied from t68) -> res/bird_final.txt ->
pictures draw/final_probe, draw/rqwrong_T69* -> videos draw/videos/*_T66c_vs_T69.mp4.

## Next steps (for whoever resumes)
1. Look at draw/probe/p7 sheets (bird 150/190, y61b animal, s9100 dark ball vs contact shadow, s300 carpet, s301 tile). Check that the
   bird and grass are each one region and the bird is not merged with the pot/grass.
2. Dev: compare res/dev_r1.txt / dev_r1n.txt with dev_r0.txt. r0 must equal t68 r0 (identity). If a dev fix is needed (max 2 dev
   iterations), re-run q69d.sh, then q69f.sh.
3. Final table res/t69_main_table.md vs T66c / T68a; acceptance list (bird mostly held, pooled false, major rate, wrong held, hits, s233).
   Every false / major-spill frame is drawn by the dsc / score scripts under draw/<set>_T69_C12_S3+S4/; wrong re-acquisitions are drawn under draw/rqwrong_T69/.
4. Write res/t69.md, finish this HANDOFF, back up the design doc (.bak_t69_2026-12-29), append §119.
5. Cleanup: delete out/dev and out/final of non-chosen variants; keep summary logs.
Open risks: CRV may be permissive (moving lights also cover/reveal; gated only by light2 != light). Tile floors split per tile, so
re-acquisition may land on a tile piece (the statistics match should reject it; check rqwrong). Snap runtime (crop segmentation per held frame).

## FINISHED 2026-12-29 (second agent)
- Queue 1 DONE (probe p7, dev r0/r1/r1n, finals T69 / T69n, table, pictures, videos). r0 = T68 r0 (identical except timings).
- Dev iteration 2 (the last one allowed): mk_hold69.py adds RQV and CRS (default off; mk_hold69.py.bak_r1 / hold69_r1.py / tex69.py.bak_r1 =
  the r1 code). With these off, hold69.py = r1 (r0b = r0).
  * RQV: a re-acquisition candidate's static test uses only px not covered by the object at fe / lm, plus a flat-zone outline test;
    static structure is banned for the rest of the search.
  * CRS=2: cover/reveal must beat 2x the 1-px self-shift switch rate.
  * Queue 2 (q69q2.sh): r0b, r2, final T69v, table with T69v, pictures, videos. DONE.
- Result: T69 meets acceptance except wrong held 39 -> 53 (one CRV hold on a static box face, camo_wood s304 6-19).
  * T69v fixes the wrong held, but loses the bird (0 of 22); T69n has a 7.1 % spill rate.
  * Chosen variant = T69 (best candidate; adoption is the caller's / user's decision).
  * Kept out/final_T69; deleted out/dev, out/final_T69n and out/final_T69v (summary logs, res/holdlogs, drawings and videos kept).
- res/t69.md = full report; design doc §119 appended (backup .bak_t69_2026-12-29).
- Note: res/runtime_*.txt lacks the "T69 steps" line, because the q69f awk has a newline inside printf. The values are in res/t69.md,
  computed from the time_*.txt columns 24-26.

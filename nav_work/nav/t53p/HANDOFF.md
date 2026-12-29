# t53p: T53p = T53n (t53c T53 frozen + CEXT=0) + "unknown is not evidence" own-evidence rule (design 055 §99). HANDOFF 2026-12-23 -- FINISHED, NOT ADOPTED (see Decision)
Rules: offline only, CPU, no NN / mono depth / GPU / robot; 2 heavy workers max. Python ~/MicroduckLab/.venvs/vision-sim/bin/python.
t53c / t53d / t47 / t51 / t53 / t54rec untouched (t53d T53n eval chunks only read by prb53 / cmp53p / dev scripts).

## Changes (switches seg53.PS3 OWNE, ZPRUNE; con53.CP OWNV=6 OWNF=0.5 OWNT=20 EB=7 ONB=7 OZB=5 OINF=1; FROZEN = *_frozen.py; probe round 1 = *_p1.py)
- OWNE (seed): a strict seed that passed body_test must also contradict on its OWN tested px: band 2 px, minus image-border band EB=7,
  minus px with < OWNV=6 valid lags, minus edge bands of MOVING neighbour zones (neighbour whose other edges contradict owns the shared
  occlusion edge), minus edges shared with another contradicting body; unknown (< OWNT=20 tested or < OWNF of own px) or static -> veto.
- ZPRUNE (every output frame start-2..end+2, after trim): every colour zone of the outline except the largest stays only if its own edge
  band (away from the other zones of the outline and the image border) is 'moving'; UNKNOWN or STATIC -> removed.
- dev iteration 1 (the only one), OINF: contradicting fraction over informative-or-contradicting px (|n.U_k| >= max(3 tau, 2) on >= 3 lags,
  U_k = object's image motion fitted on its contradicting px); too few of them -> unknown.

## Coordinator diagnosis of s217 3944/3950/3953/3955 (logs/diag_face_p1.txt, diag_face_p2.txt, diag_face_tau.txt; dev/diag_face*.py)
The right side face zone was removed in all 4 p1 frames as 'static' (p1: fraction over ALL tested own px < BFRAC 0.15):
  3944 zone 10: own px band 314 -> -shared 290 -> -border 266 tex, tested 256, informative 0, contradicting 0  -> 'static' (fcon 0)
  3950 zone 6:  525 -> 500 -> 500, tested 498, informative 0, contradicting 59 (all on the bottom edge 49/118)    -> 'static' (0.118)
  3953 zone 6:  498 -> 473 -> 473, tested 471, informative 20, contradicting 54 (top 13, right 24)               -> 'static' (0.115)
  3955 zone 3:  131 -> 91 -> 83, tested 76, informative 0, contradicting 3                                         -> 'static' (0.039)
TRUE CAUSE (the earlier "edges parallel to the motion" claim was WRONG): the camera moves fast; per-px tolerance 3 tau = 10-67 px (REL x |flow|
+ KAP x parallax) exceeds the face's own image motion |n.U_k| (median 1-38 px; U_k itself erratic between lags), so nearly no own px is
informative and most own px neither contradict nor show static evidence: they are CANNOT-TELL. p1 counted cannot-tell px as static
(denominator = all tested px). Positive static evidence (informative AND not contradicting) was 0 px in 3944/3950/3955 and 7 px in 3953.
p2/OINF fixed the denominator (3950 -> moving 1.0, 3953 -> moving 0.885: restored), but 3944 (ninf 0) and 3955 (ninf 3) are now 'unknown'
and STILL REMOVED (IoU 0.80 / 0.65 in p2 too): ZPRUNE removes unknown zones, which contradicts "unknown neither adds nor removes".
So OINF fixed the cause for zones that have contradicting px, not the rule itself.
Effect of the distinction on the full eval (logs/prune_kind.txt, dev/prune_kind.py; kinds from the chunk logs): spill frames fixed vs T53n
  tune 3 (s217 160 unknown, 161 static, 162 unknown); seen233 24 (10 unknown only, 11 static+unknown, 3 static only);
  clean54 9 (5 unknown only, 2 static+unknown, 1 static, 1 none). Zones pruned in output frames: tune 44 unknown / 19 static, seen 184 / 64,
  clean54 281 / 100. => most of T53p's spill gain comes from removing UNKNOWN zones; with "remove only on positive static evidence"
  at least tune 2/3, seen 10/24, clean54 5/9 of the fixes would be lost (static+unknown frames: not decidable without a re-run). Not re-run.

## Probes (frozen p2 = p1 on all must-pass windows; logs/qp_p1.out, qp_p2.out; T53n eval reference logs/ref_T53n_eval.txt)
s218 t170-174 (2612-2678) 36/37 = 97 % found 0 false; s218 t450-454 0 movers; s217 8826-8880 curtain 0 false; s233 9625-9645 0 false
(found 0/9 in the probe window, same as the T53n probe; the eval chunk has 9/9); s233 2280-2390 no rug, 0 spill; spin 2357-2360 0/4,
exit 2361-2368 0/7 (still MISSED, as T53n). Tune spill probes: s217 140-170 spill 6 -> 2, s217 7440-7500 1 -> 0, s217 3925-3965 2 -> 2.

## Full eval (res/cmp_T53p.md; T47 | T53n | T53p)
tune: false 0|0|0, false-free 100 %, spill events/frames 3/17|2/5|2/2, scored spill frames 13|5|2, found 27.1|52.1|52.1 %, end<=2 69.2|68.0|68.0 %, middle 100 %, IoU 0.792|0.829|0.821
seen s233: false 0|0|0, spill 1/3|7/39|3/11, spill frames 3|32|8, found 41.1|78.6|78.6 %, end 78.3|79.5|79.5 %, middle 100 %, IoU 0.693|0.857|0.861
clean54 all: false 0|0|0, spill 3/13|14/30|10/28, spill frames 13|29|25, found 13.0|44.9|44.9 %, end 88.9|83.9|83.9 %, middle 100 %, IoU 0.923|0.878|0.866
  normal: spill frames 4|29|25, found 11.5|49.2|49.2 %, IoU 0.939|0.883|0.872; STILL: all 0 / 0 found; PEER: spill frames 9|0|0, found 33.3|16.7|16.7 %
Runtime T53p 638-1280 ms/frame (mean 831 tune, 960 seen, 869 clean54; M1, 1 thread, 2 workers). Queue 04:48 -> 10:33 (5.75 h, expected 5.8 h).
The main target type is NOT fixed: s270 5746-5756 wall strip at the top-left border passed body_test AND own_test as seeds 5747-5751
(no veto logged; the box behind it was not judged a moving neighbour). New: s270 6854-6858 were misses in T53n, now found but with small spill.

## Decision
NOT adopted: clean54 spill 25 frames vs T47 13 (normal 25 vs 4); seen 8 vs 3. Also the frozen ZPRUNE removes UNKNOWN zones, against the
principle (coordinator 2026-12-23). Next (suggested): ZPRUNE removes only on positive static evidence (informative non-contradicting px >=
OWNT, fraction over them); unknown zones are kept if already in the outline but must never ADD (apply the own-evidence test where a zone
is added: carry50 zone selection and the seed union), and fix the moving-neighbour test for the occlusion edge (s270 type) - it needs the
same informative-px logic, because with fast camera motion tau swamps the box's own edges.

## Files
seg53.py con53.py eval53.py (= *_frozen.py), *_p1.py, evalrun.py (T53p), evalset.sh, postset.py, post53.py, drawset.py, prb53.py, clip51.py,
probe53p.py, qprobe.sh, qall.sh, cmp53p.py, dev/diag_face.py, dev/diag_face2.py, dev/prune_kind.py.
Wrong frames: draw/sets/{tune,seen233,clean54,clean54n,clean54s,clean54p}_T53p/wrong/ (lists res/sets/wrong_*_T53p.txt). Probe drawings draw/p1_*, p2_*.
Videos: draw/sets/*_T53p/v*.mp4 (33, all h264/avc1, full decode 0 errors: logs/video_check.txt).
No jobs or waiters of this agent are running.

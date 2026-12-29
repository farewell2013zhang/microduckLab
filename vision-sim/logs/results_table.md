# Online tracker results (10 tuning worlds, seed 300 / tile_* 301)

Scoring (debug/design_036/score.py, the user's rules of 2026-11-07): a frame counts once the target is wholly in
the picture and has moved 10 px against the background (pixels, not frames); after that, whenever it is wholly in
the picture (coming back in counts at once); a run's first 4 frames are the tracker's warm-up and never count.
Closed loop: the head follows the tracker, so a change also changes what the camera sees; one run per world.
Each change goes in behind a TRACKER_FLAGS switch and is kept only if it wins here with every error explained.

## Lock rate (% of counted frames aimed within 3 deg of the target)
| version | carpet_rolling | plain_crossing | pulsing_light_circle | pulsing_light_wood | stop_and_go | tile_approach | tile_fast | walker_on_wood | wood_circle | wood_fast | mean | not object (frames) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 036base | 92.0 | 97.5 | 72.2 | 93.9 | 80.7 | 81.8 | 91.4 | 98.9 | 84.1 | 95.7 | 88.8 | 21 | old baseline: 036h code + calibrated mixture |
| **036b = new baseline** | 99.4 | 97.5 | 99.4 | 96.9 | 99.4 | 99.4 | 95.1 | 98.3 | 94.9 | 95.7 | 97.6 | 7 | chroma, follow, stophold, seethrough, switch2 |
| 036b without chroma | 99.4 | 97.5 | 99.4 | 96.3 | 99.4 | 99.4 | 95.1 | 98.9 | 92.6 | 95.7 | 97.4 | 10 |  |
| 036b without follow | 99.4 | 87.1 | 59.3 | 96.9 | 99.4 | 98.3 | 28.2 | 98.3 | 89.2 | 95.7 | 85.2 | 8 |  |
| 036b without stophold | 90.3 | 97.5 | 96.0 | 96.9 | 80.7 | 99.4 | 95.1 | 98.3 | 94.9 | 95.7 | 94.5 | 7 |  |
| 036b without seethrough | 99.4 | 97.5 | 99.4 | 96.9 | 99.4 | 99.4 | 95.1 | 98.3 | 94.9 | 95.7 | 97.6 | 7 |  |
| 036b without switch2 | 99.4 | 97.5 | 99.4 | 96.9 | 99.4 | 92.5 | 95.1 | 98.3 | 94.9 | 95.7 | 96.9 | 12 |  |
| 036b + pxdiscover | 100.0 | 97.5 | 100.0 | 96.9 | 98.3 | 100.0 | 100.0 | 58.0 | 100.0 | 100.0 | 95.1 | 27 | not adopted |
| 036b + followcheck | 99.4 | 90.8 | 59.3 | 96.9 | 99.4 | 98.3 | 59.5 | 98.3 | 89.2 | 95.7 | 88.7 | 9 | not adopted |
| 036b + both | 100.0 | 87.7 | 92.0 | 73.0 | 71.1 | 100.0 | 100.0 | 92.5 | 63.1 | 100.0 | 87.9 | 16 | not adopted |
| 036base + loom | 92.0 | 97.5 | 72.2 | 93.9 | 80.7 | 81.8 | 91.4 | 98.9 | 84.1 | 95.7 | 88.8 | 21 | no decision changed; not adopted |

## Well outlined (% of counted frames: outline <= 25 % off the object and covering >= 60 % of it)
| version | carpet_rolling | plain_crossing | pulsing_light_circle | pulsing_light_wood | stop_and_go | tile_approach | tile_fast | walker_on_wood | wood_circle | wood_fast | mean | not object (frames) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 036base | 92.0 | 93.9 | 71.6 | 85.3 | 80.7 | 81.2 | 37.7 | 98.9 | 79.5 | 89.4 | 81.0 | 21 | old baseline: 036h code + calibrated mixture |
| **036b = new baseline** | 99.4 | 95.1 | 85.2 | 85.9 | 98.9 | 85.8 | 33.3 | 97.7 | 83.0 | 89.4 | 85.4 | 7 | chroma, follow, stophold, seethrough, switch2 |
| 036b without chroma | 99.4 | 93.9 | 94.9 | 82.2 | 98.9 | 97.7 | 35.2 | 98.9 | 88.6 | 89.4 | 87.9 | 10 |  |
| 036b without follow | 99.4 | 81.6 | 58.2 | 85.9 | 98.9 | 95.5 | 2.8 | 97.7 | 83.5 | 89.4 | 79.3 | 8 |  |
| 036b without stophold | 90.3 | 95.1 | 94.9 | 85.9 | 80.1 | 85.8 | 33.3 | 97.7 | 83.0 | 89.4 | 83.6 | 7 |  |
| 036b without seethrough | 99.4 | 95.1 | 85.2 | 85.9 | 98.9 | 85.8 | 33.3 | 97.7 | 83.0 | 89.4 | 85.4 | 7 |  |
| 036b without switch2 | 99.4 | 95.1 | 85.2 | 85.9 | 98.9 | 89.6 | 33.3 | 97.7 | 83.0 | 89.4 | 85.8 | 12 |  |
| 036b + pxdiscover | 99.4 | 89.0 | 94.9 | 69.9 | 97.2 | 98.9 | 86.9 | 57.4 | 48.3 | 92.0 | 83.4 | 27 | not adopted |
| 036b + followcheck | 99.4 | 83.4 | 58.2 | 85.9 | 98.9 | 95.5 | 30.2 | 97.7 | 83.5 | 89.4 | 82.2 | 9 | not adopted |
| 036b + both | 99.4 | 82.8 | 91.5 | 54.1 | 69.7 | 98.9 | 86.9 | 92.5 | 53.4 | 92.0 | 82.1 | 16 | not adopted |
| 036base + loom | 92.0 | 93.9 | 71.6 | 85.3 | 80.7 | 81.2 | 37.7 | 98.9 | 79.5 | 89.4 | 81.0 | 21 | no decision changed; not adopted |

Current baseline 036b: TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2 (data/seq036sw2b; reproduces
frame for frame). seethrough changed nothing on these worlds (its one case lay on untextured tile; switch2 caught
it); kept as the only light test that does not rest on the network. Remaining errors: outlines that take in a
neighbouring object (6 frames), wood_circle's first lock on a still pole, tile_fast outline (ball cut by its own
shading), slow first lock where the target needs > 10 px.

037 pieces2 (TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2,pieces2; data/seq037p2i; score.py; well outlined %
per world, columns as above order carpet, plain, pulsing_circle, pulsing_wood, stop_and_go, tile_approach, tile_fast,
walker, wood_circle, wood_fast | mean lock | mean outline | not object):

| run | carpet | plain | p_circle | p_wood | stop_go | tile_appr | tile_fast | walker | wood_circ | wood_fast | lock | outline | not obj | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 036b baseline | 99.4 | 95.1 | 85.2 | 85.9 | 98.9 | 85.8 | 33.3 | 97.7 | 83.0 | 89.4 | 97.6 | 85.4 | 7 | |
| 037 pieces2 (p2i) | 97.2 | 95.7 | 98.9 | 96.9 | 97.2 | 93.8 | 82.1 | 99.4 | 95.5 | 91.3 | 98.6 | 94.8 | 0 | lock never worse; not yet adopted |

pieces2 = one partition of the whole frame per frame; a region grows by the pieces whose own pixels vote that they
move with it (sign test against staying put, and against a motion of their own); enclosed pieces join unless their
pixels say otherwise; overlapping regions merge only when their motions agree; the target's velocity is its pixels'
measured shift, not its centroid's step. Errors (samples/design_037/errors_p2i/list.txt): almost all a body cut along
its shading or a cube face (the "own motion" test calls a rigid body's 0.5-0.7 px differential motion another
object: the shift is known to 0.01 px from noise); plain_crossing f21 and pulsing_light_circle f144 take in a
neighbour (not yet explained). Occlusion strip along the shared edge (edge_regions._occlusion, unused) does not
separate the cases in one frame: one body 0.09-0.16 unexplained, two bodies 0.01-0.82.
| 037 pieces2 + one-pixel slip (p2j) | 98.9 | 96.3 | 98.9 | 96.3 | 97.2 | 98.9 | 84.0 | 96.6 | 97.2 | 85.8 | 97.5 | 95.0 | 7 | not adopted; reverted to p2i |

p2j: "a motion of its own" counted against joining only when at least one pixel off the region's. Shading cuts
mostly healed, but a flat still region next to the target (floor strip, pillar face) takes the target's motion from
the one edge it has, the shared one; joins the target's pieces; and under a pixel apart then merges with the target
(walker f141: box at 0.3 px/frame against a still pillar; pulsing_light_circle f142, and p2i's f144, the same floor
strip). wood_fast f105 (robot step, |t| 7.2 mm): a box's side face paired with a 31 px motion. Root: edge ownership
(a shared edge belongs to the one in front; a region with no evidence but a shared edge has no motion of its own),
and single-frame ambiguity of sub-pixel relative motion. Code: debug/design_036/pre_sensor_backup/edge_regions_p2j_onepixel.py.

Current baseline 037a (adopted 2026-11-08): TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2,pieces2
(data/seq037p2i; reproduces frame for frame). Previous 036b kept for comparison.

037L layers (TRACKER_FLAGS=...,pieces2,layers): pieces of the whole frame assigned to motion layers together.
| run | carpet | plain | p_circle | p_wood | stop_go | tile_appr | tile_fast | walker | wood_circ | wood_fast | lock | outline | not obj | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 037a (p2i) | 97.2 | 95.7 | 98.9 | 96.9 | 97.2 | 93.8 | 82.1 | 99.4 | 95.5 | 91.3 | 98.6 | 94.8 | 0 | baseline |
| L1 | 60.2 | 96.9 | 99.4 | 96.9 | 98.9 | 99.4 | 90.1 | 94.9 | 98.9 | 97.7 | 98.2 | 93.3 | 71 | wake of the target voted with it |
| L2 | 99.4 | 96.9 | 94.3 | 96.9 | 94.3 | 99.4 | 93.8 | 57.4 | 95.5 | 94.4 | 98.0 | 92.2 | 71 | still pole with parallax joined |
| L3 | 99.4 | 96.3 | 99.4 | 96.9 | 98.3 | 99.4 | 94.4 | 87.1 | 98.9 | 100.0 | 97.7 | 97.0 | 14 | joint affine bent to fit a still pole |
| L4 | 99.4 | 96.9 | 99.4 | 96.9 | 98.9 | 98.3 | 95.1 | 97.7 | 98.9 | 98.3 | 98.4 | 98.0 | 1 | two-way prediction grouping |

L4 (data/seq037L4; errors samples/design_037/errors_L4/list.txt): lock no worse than 037a except walker (97.7 vs 99.4:
f79-82 outline only the box's side face). Left: single frames missing one cube face / part of a ball (prediction
test between faces of a turning body), first-lock frames inherited, plain_crossing f21 inherited. Tracker time
median 169 -> 207 ms, 90 % 263 -> 314 ms. Steps: whole-frame pieces; each piece's own shift; still = H with the
frame's own spread plus each piece's parallax segment (still_set); votes own vs best still, the wakes of other
movers left out; provisional candidates grouped when each one's motion explains the other better than still (and
the network puts them on the same side); groups tested for significance; ownership: a group still without the
bands it shares with others is background; neighbours by layer motion vs still, undecided by the user's rule;
ranked by motion log-likelihood ratio plus the network's prior log-odds.

Current baseline 037b (adopted 2026-11-09): TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2,pieces2,layers
(data/seq037L4). Mean lock 98.4, well outlined 98.0, not object 1. Previous: 037a.

| L5 | 99.4 | 96.9 | 99.4 | 96.9 | 99.4 | 99.4 | 95.1 | 99.4 | 99.4 | 99.4 | 98.6 | 98.5 | 1 | grouping test leaves out only other movers' wakes |

L5 (data/seq037L5; errors samples/design_037/errors_L5/list.txt): the two-way grouping test had dropped both pieces'
own wakes too, so a flat cube face (evidence only at edges: leading edge shared, trailing edge in its own wake) had
nothing left and faces split (wood_fast f57, tile_approach f142, walker f79-82). Now only other movers' wakes are left
out, as in the votes. Left: first-lock frames (inherited), plain_crossing f21 (inherited), wood_fast f168 (shadow and
a floor streak joined the cube).

Current baseline 037c (adopted 2026-11-09): same flags as 037b (chroma,follow,stophold,seethrough,switch2,pieces2,layers),
code with the L5 wake fix (data/seq037L5). Mean lock 98.6, well outlined 98.5, not object 1. Previous: 037b.

First-lock work (2026-11-09; outline / lock per world in score.py output, counted frames differ: 1733 vs 1716)
| run | flags beyond 037c | lock | outline | not object | note |
|---|---|---|---|---|---|
| F2 | precise | 98.4 | 97.8 | 0 | piece shift uncertainty, area-weighted still spread, truncated cost; layers run without pairs. First locks no earlier; 268 ms median (209) |
| F3 | precise, regionpaths | 98.9 | 98.7 | 7 | region paths followed every frame: first-lock frames gone except plain/pulsing_wood f17-20 (head turning). tile_fast f93-98 switch to the bouncing ball's shadow (old blob rival) |
| F4 | precise, regionpaths, detectalways | 98.5 | 98.2 | 19 | locks while the head turns: plain_crossing f18-23 on the reflection, pulsing_light_wood f18-23 on the shadow (the ball not yet proven) |
Errors drawn: samples/design_037/errors_F3, errors_F4 (list.txt). Lights are rejected by the network cue only: step 3 needed before detectalways.
| F5 | precise, regionpaths, detectalways, waitbest, lightodds | 99.6 | 99.1 | 0 | lock the top-ranked region only (wait for it); a blob rival/candidate likelier light than object by the network is refused however long it lasts. 271 ms median (L5 209) |
F5 (data/seq037F5; errors samples/design_037/errors_F5/list.txt): per world lock/outline: carpet 100/100, plain 98.8/98.8,
pulsing_circle 100/99.4, pulsing_wood 98.8/96.9, stop_and_go 100/99.4, tile_approach 100/100, tile_fast 100/99.4,
walker 98.3/98.3, wood_circle 100/100, wood_fast 100/98.9. Left: first frames plain/pulsing_wood f17-18, partial outlines
(pulsing_wood f19-20 and f130, pulsing_circle f146, stop_and_go f159, walker f150-151 side face, wood_fast f76/81),
walker f111 aim off, tile_fast f124 extra 0.35. Step 3 data: debug/design_038/cues_F3.jsonl (network alone: 6 errors in
3000 regions leave-one-world-out; stacking cue hurts when combined: a body cut top/bottom looks stacked).

Current baseline 037d (adopted 2026-11-09): TRACKER_FLAGS=chroma,follow,stophold,seethrough,switch2,pieces2,layers,precise,regionpaths,detectalways,waitbest,lightodds
(data/seq037F5). Mean lock 99.6, well outlined 99.1, not object 0. Previous: 037c.
| F6 | 037d flags, precise fixed | 99.8 | 99.8 | 0 | piece uncertainty no longer gates votes (walker f150: a flat turning face silenced); raw guess only when the search ends on its edge (border pieces at exactly 0 shrank the spread). Left: plain/pulsing_wood f17-18 only. 260 ms median |
Held-out check (seed 303, 6 worlds never used in 037): data/held037c vs data/held037F6.
Held-out seed 303 (6 worlds never used in 037), lock / outline / not object:
| run | camo_wood | capsule_carpet | cylinder_tile_pulsing | rival_on_wood | stop_and_go_wood | walker_on_tile | mean |
|---|---|---|---|---|---|---|---|
| 037c | 98.3/93.8/0 | 97.5/97.5/0 | 79.5/78.4/33 | 94.7/94.0/7 | 99.4/99.4/0 | 97.5/96.9/0 | 94.5/93.3/40 |
| F6 | 100/93.2/0 | 99.4/99.4/0 | 100/98.9/0 | 100/100/0 | 100/100/0 | 93.9/93.9/0 | 98.9/97.5/0 |
Errors: samples/design_037/errors_held037c, errors_held037F6. F6 left: walker_on_tile f19-26 locked on the box's narrow side
face (aim off), camo_wood f81-92 partial (brown box on wood, as 037c), cylinder f150-151 partial, first frames.

Current baseline 037e (adopted 2026-11-09): same flags as 037d, code with the F6 precise fixes (data/seq037F6; held-out
data/held037F6). Tuning worlds 99.8 / 99.8 / 0; held-out seed 303: 98.9 / 97.5 / 0. Previous: 037d.
| F7 | 037e + borrowed, ownvotes | 99.5 | 97.6 | 35 | NOT adopted. walker f145-179: the still green pillar and the shadow joined the box (votes on own pixels only took away a flat still piece's own edges, which lie in its band). Held-out: 98.6 / 96.9 / 7 (rival_on_wood f4,f31-36 first lock on the other ball) vs 037e 98.9 / 97.5 / 0 |
| F8 | 037e + carry, borrowed | 99.7 | 95.0 | 78 | NOT adopted. tile_fast f70-113 (floor/reflection round the ball) and walker f145-179 (still pillar and floor) joined the target; held-out 98.5 / 96.0 / 9. borrowed is common to F7 and F8: the walker failure blamed on ownvotes in F7 is more likely borrowed's |
| F9 | 037e + carry | 99.8 | 99.6 | 1 | carry alone: no measurable change (held-out 98.9 / 97.5 / 1 vs 037e 98.9 / 97.5 / 0); tile_fast f86 extra 0.36, rival_on_wood f113 extra 0.51. walker_on_tile side face unchanged |
| F10 | 037e + substill | 99.6 | 99.6 | 0 | still shift refined to a fraction of a pixel (walker f145 pillar fixed in one frame). Slightly worse: walker f92, f111 top/side face only, plain f19; held-out 98.8 / 97.3 / 0 vs 98.9 / 97.5 / 0. Not kept (user: keep only if no worse outside slow motion) |
score.py --slow (user rule 2026-11-09: <= 1 px a frame counts as stopped; after 3 s such frames leave the main score): no world has a slow run longer than 30 frames, so main scores are unchanged.
| F11 | 037e + still1px | 99.6 | 99.5 | 0 | still set grown by 1 px (user: <= 1 px a frame need not be told from still). Mixed: tuning slightly worse (plain f19, walker f144, wood_circle f150/152 partial); held-out better 98.9 / 98.5 / 0 vs 98.9 / 97.5 / 0 (camo_wood 93.2 -> 98.3 outline) |
Floor check (debug/design_038/floor_check.py, network floor_prob > 0.5 vs the floor geom): precision 99.7 / 99.6 %,
recall 97.6 / 98.2 % (tuning / held-out); but 20-42 % of the floor within 4 px of an object is missed (the map is coarse
at boundaries): the network gives the floor's interior; who owns the boundary has to come from motion and occlusion.
| F12 | 037e + carry (gated by appearance), borrowed | 99.6 | 99.5 | 0 | carry now only where the pixel is explained by its shift (tile_fast f70: uncovered floor inherited the ball's evidence). Held-out 98.6 / 96.3 / 7: rival_on_wood first lock on the 5x slower rival again (as in every run with borrowed), camo_wood and cylinder partial. Not adopted |
| F13 | 037e + floorstill, still1px, floorwake | 99.6 | 99.4 | 1 | held-out 96.7 / 95.9 / 27: cylinder_tile_pulsing f149-168 switched to the floor reflection, rival_on_wood first lock on the slow rival (as with borrowed). Not adopted |

### x sweep (STILL_PX = 2,3,5,7; base F11 flags). NOTE: STILL_PX drove BOTH the tracker's still tolerance (still1px) and the scoring slow threshold.
| x | tuning lock/outline/not-obj | held 303 lock/outline/not-obj |
|---|---|---|
| 1 (F11) | 99.6 / 99.5 / 0 | 98.9 / 98.5 / 0 |
| 2 | 99.5 / 99.2 / 0 | 98.9 / 97.9 / 0 (camo outline 98.3->94.9) |
| 3 | 99.6 / 99.5 / 0 | 98.7 / 95.6 / 10 (camo 10 not-object) |
| 5 | 99.2 / 99.0 / 0 | 93.7 / 87.1 / 32 |
| 7 | 96.0 / 95.3 / 0 | 88.2 / 79.3 / 52 |
Score-only rescoring of the x=1 recordings with x=2..7: main scores unchanged (99.6/99.5/0, 98.9/98.5-98.6/0); slow frames already tracked (lock 100, outline 93-100).
Conclusion: larger tracker tolerance makes slow movers look still (camo_wood, cylinder_tile_pulsing). Keep tracker tolerance 1 px. Scoring x hardly matters.
Errors: samples/design_037/errors_{seq,held}037X{2,3,5,7}. Fresh check: data/fresh304F11.
Fresh seed 304 (never used before), x=1 / F11 flags: 98.8 / 97.7 / 0 (camo 97.7, capsule 98.8, cylinder 96.0, rival 100, stop_and_go 100, walker_on_tile 93.9). Same as 303 within ~1 pt. Errors: samples/design_037/errors_fresh304F11 (23 frames). Seed 304 is now used.

### design_039 (2026-11-10)
- wakefit (other movers' wakes count for a piece when its own shift explains them): tuning 99.6/99.2/0, 303 98.7/97.3/7, 304 98.7/97.9/7 (rival_on_wood: slow green ball locked first). User: leading edge in the side face's wake should not count; the trailing edge must decide.
- Cause of rival: lock chose the region with most motion evidence (rank), not the fastest. fastest flag v1 (likeliest within the moving-together group): tile_fast locked the ball's reflection all run (tuning 89.6/89.2/4). v2: top of the moving-together stack. Quick: tile_fast 100/100, rival_303 100/99.4, plain_crossing 98.2.
- Seed 305 (used now): F11 98.8/98.1/0, F11+fastest(v1) 98.8/98.1/0, F11+wakefit+fastest(v1) 98.9/98.2/0 (walker 93.9->94.5 only).
- trailedge: backward votes on the strip where the piece was and is not now. walker_303 f17: front face trailing strip 154 moving/11 still. Remaining weakness: still shift s for the face is (8,0) vs own 9.5 (parallax still set for unknown depth) and edge pixels sliding along themselves vote still.
- Running: run039b (F11, trailedge+fastest, wakefit+fastest, fastest) on tuning and fresh seed 306.
- Edge-by-edge motion (user's method; debug/design_039/edge_vel.py, analysis only): each straight side (>= 8 px) of a piece, 1-D match along its normal.
  walker_303 front face: trailing edge moves 9.4 (f17) / 10.2 (f20) / 8.3 (f21) / 11.8 (f24) px; still range at that edge [-7.2,0.3] f17, [0,0] f20, [-1.1,28.9] f21 -> outside at every frame. Top/bottom sides ~0 (parallel to motion: no conflict).
  Conflicts: (1) opposite vertical sides differ 1-4 px: the 'walk' box changes width (geom size oscillates) -> needs scale, not a fault; (2) 8-14 px corner sides: matches ambiguous (second dip ~ as good), wild values; (3) per-side sd from noise alone (0.01-0.03 px) far too small: misfit not captured.
  Drawings: samples/design_039/edgevel_walker303_f{17,20,24}.png (arrows 3x the measured normal motion; red = beyond still range).
- run039b (fastest v2 = top of moving-together stack). Tuning: F11 99.6/99.5/0, +fastest 99.6/99.5/0, +trailedge+fastest 99.6/99.4/0, +wakefit+fastest 99.6/99.2/0.
  Fresh seed 306 (never used before): F11 98.8/97.9/0; +fastest 98.8/97.9/0; +trailedge+fastest 99.4/98.1/0 (walker 93.9->97.5); +wakefit+fastest 99.4/98.8/0 (walker 97.5, camo 97.2->98.9).
  trailedge+fastest on 303+304: 99.5/98.7/0. Errors: samples/design_039/errors_{seq039b*,fresh306b*,held039bTF}.
- edge_vel3 (curved edges: runs fitted on summed per-point cost curves over a velocity grid; corners = smoothed outline leaves raw by >= 1 px; profile 3 px inside):
  balls now moving (carpet_rolling f20 5 runs, v_x -7.2..-8.2; top/bottom runs differ in v_y = looming). edge_calib3 on still floor runs: gap median 1.4 (chi2(2) 1.39) but 90 % 36, 99 % 269, 99.9 % 1273 -> EDGE_TAIL 10.8 (noise model too narrow for ~10 % of runs). Points whose search range the earlier frame did not see are now dropped (stop_and_go f5 view edge).

- 2026-11-10 disk cleanup (user approved): deleted 65 superseded recording folders in data/ (~85 GB). Kept concepts, light_edges, heldout303, seq029_newnet, seq037F11, held037F11, fresh304F11, fresh305F11, fresh306b{F11,FA,TF,WF}, seq039b{TF,FA}, held039bTF. The scores above are still valid; deleted runs can be re-recorded from the snapshots in debug/design_036/pre_sensor_backup/.

### 2026-11-10 edge_vel4 (analysis only, debug/design_039/edge_vel4.py)
New vs v3: per-point normal-angle error (structure tensor, random + worst-case second-structure bias); exact cost reads + pattern-search refinement; still gap with the camera error profiled out; per-edge nuisance turn omega (prior 0.05 rad) and piece scale prior 0.05; edge-end validity |t.v| <= reach to corner, point set and widening fixed by the reference (piece) motion; shared-edge rule (edge bordering a piece judged moving: no velocity, no vote, contradiction recorded; passes iterated); 2-D uncovered test, exact at fractional shifts, votes only on the edges' motion.
- Test frames: walker_on_tile s303 f17/f20/f21/f24 front face MOVES, v (9.9,0.3)/(11.0,0.6)/(8.2,0.6)/(12.8,0.1) vs truth ~(10.5,0.5)/(10.5,0)/(8.5,0.5)/(10,0.5). Side face f21 STAYS (miss, all edges abstain/shared); side-face v_y wrong (14-20) f17/f20. Balls carpet f20 (-7.1,-0.9) vs (-7,0.5) scale sign wrong; tile_fast f20 (3.1,3.9) vs (3,3); pulsing f73 (2.5,1.1) vs (3,1.5). All MOVES.
- Piece-level calibration (edge_calib4.py, seq037F11, every 30th frame, 3 still floor pieces/frame): first version 35/179 = 19.5 % false moving (uncovered test alone, integer grid + min over 6561 shifts); after fix 2/179 = 1.1 % (aim 0.1 %). Both false: a single edge along a thin bright floor line (pulsing_light_circle f5 p222, stop_and_go f5 p248), others abstaining. Drawings: samples/design_039/errors_edgevel4_calib_*.png
- Edge gap to still on still floor runs: 50/90/99/99.9 % = 2.4/10.4/71.7/106.8.
- 1 px still rule (user): staying = any motion within STILL_PX=1 of a still shift (camera error on top), refined on exact costs; per-edge three states MOVING / STILL / cannot tell; a piece whose every outline point (scale included) moves under 1 px of a still shift STAYS. Calibration (same 179 still floor pieces): 0 called moving (was 1.1 %, then 1.7 % from a 0.25 px still grid, fixed by refinement). 179 pieces cannot show 0.1 %; a larger run is needed. Test frames unchanged (walker side face f21 still a miss). tile_approach f90/f150 (edges move <=~1 px): STAYS, consistent with the rule; no scene has a looming target whose outline moves >1 px with a still centre, so the scale part of the rule is untested.
- Per-edge test at one widening (the edge's best moved along its unfixed direction to nearest still); far-floor distance cap tried and switched off (it cut walker f17's own top edge). Three edge states. seq037F11 179 still floor pieces: 0 called moving at x = 0.25, 0.5, 1. x_data (smallest claimed motion of still floor edges, 260+ edges): see below. Test frames: same as before (all targets MOVES except walker f21 side face).
still floor edges 274; claimed motion d_e quantiles 50/90/99/99.9/max: [0.   0.02 0.05 1.08 1.43]
share of edges claiming at least 0.25/0.5/1/2 px: [0.0036, 0.0036, 0.0036, 0.0]

### 2026-11-11 edge_vel5 (per-edge 2-D: deep strip + outside check + boundary position)
- v5b (boundary term, per-point chi, POINT_CORR 2.2): calib 9/179 = 5.0 % false moving; edge gap 50/90/99/99.9 = 2.6/14.1/52.2/92.8; test frames: walker f17 front missed, other 10 MOVES.
- Boundary error measured on 580 still floor edges (edge_bcalib.py): inlier error smaller than predicted (ratio 0.36), 3 % gross mismatches, residual correlated along the edge over 3.75 points (not 2.2).
- Causes of the 9: (A) outside check failing where now's outside is itself object-coloured (low contrast / textured floor) -> uninformative, counted as against staying; (B) a long straight edge slid along itself re-pairs the two frames' noise wobble (plain_crossing f35: -25).
- v5c fixes: outside check only where now's outside differs from the object; boundary cost = only the residual's smooth part along the edge (offset, tilt, bend; B_DEG 2), divided by measured B_CORR 3.75.
- v5c: calib **0/179** false moving; edge gap 50/90/99/99.9 = 0.3/3.9/18.5/35.7. Test frames: all 11 pieces MOVES — walker f17 front (10.02,0.34) side (11.69,0.62); f20 (10.59,0.59)/(10.17,-0.25); f21 (10.36,-0.09)/(8.12,-1.84); f24 (12.25,0.2)/(9.02,-0.73); carpet (-7.48,-0.5); tile_fast (2.98,3.75); pulsing (2.0,0.72).
- Open (edge level, not piece level): soft shadow edge tilt 0.6 px under staying (likely residual light change / slope, correlated, not in the noise model); textureless short edges' strip finds a better match somewhere in +-40 px (look-elsewhere, gap 5-6). Corners for straight edges not yet added.
- Corners (edge_corner.py, CORNERS=1, default off): Foerstner point per end corner; error measured on 2740 still floor corners (edge_ccalib.py): C_NOISE 5 x unit x (A_now^-1 + A_then^-1) + C_SYS 0.15 px; chi 50/90/99 = 1.12/4.55/10.88 (chi2(2) 1.39/4.61/9.21) once the whole window must be seen in both frames (outliers sat on the warp's black border; |r| 99 % 6.1 -> 1.36 px). In v5 on the test frames: all still MOVES but walker f24 front (12.25,0.2) -> (7.86,0.39) with 3 conflicts, f21 front lost (a background neighbour flips moving/still over the passes, its shared edges set aside). Not adopted yet. Half-split test with one 4-D motion for both halves (SPLIT4=1, off): walker f21 front (10.36,-0.09) -> (7.88,0.25); not adopted.
- Corners, fixed (2026-11-11): only the piece's own corners — the outside beyond both sides of the apex must be the same region; where it changes (background one side, another piece the other) it is a junction (walker f24: the front's corners on the side face's edge were pulled by the side's motion, 8 px/frame, front -> 7.86). Corner covariance inverted with eigenvalues floored at C_SYS^2 (a gradient-free window: no information, not an error). edge_calib4 now passes lab (as the main program).
- v5 + corners (CORNERS=1, now default): calib **0/179**, edge gap 50/90/99/99.9 = 0.4/4.5/18.0/37.6. Test frames all MOVES: walker f17 (10.02,0.34)/(11.67,0.42); f20 (10.59,0.59)/(10.11,-0.56); f21 (10.36,-0.09)/(8.12,-1.84); f24 (12.27,0.19)/(9.02,-0.73); carpet (-7.48,-0.5); tile_fast (2.98,3.75); pulsing (2.06,0.94). Known defect: f24 front bottom edge gap to still -4.7 (its own best not found). SPLIT4 stays off.

### 2026-11-11 merge_flat (edge_regions.py): join pieces with no colour change across their boundary
- Cause: plain floor cut into pieces by noise. Canny's weak threshold (noise reaches it with chance 1/2) lets one chance-strong pixel lead a chain through noise; the watershed closes the gaps where regions meet. plain_crossing f5 p202: 0.22 grey levels across its outline vs band-mean noise 0.1; 7.4 % of that frame's pixels Canny edges.
- boundary_contrast: per pair, boundary in 16 px cells, band means 5 px each side, chi over (unit/2) CORR_LEN^2 (1/na+1/nb) ~ chi2(3); largest cell; None if no cell testable (unknown is not flat).
- merge_flat: join flattest first, never across a pair with a change or untested; plus a 2-D-only hold-back (thinner than 2 BLEED, contact < MIN_EDGE, rest of outline >= 95 % real edges): camo f155, the box's 4 px top-face strip touched the floor at one point of matching colour. Depth comes later from occlusions between these regions, so here: when in doubt, do not join (a wrong join deletes the boundary for good).
- Truth check (seq037F11 calibration: 3047 flat pairs, 4 different surfaces, all fog/sky at the horizon). Target safety, every 10th frame, seq037F11 + held037F11: 881 target pieces, 0 joined into non-target (before the fixes: 4 from untested pairs, 1 camo strip). Pieces 15-65 % fewer.
- Straight-extension (shape completion) cue: never fired on the data; not used.
- v5 + corners + merge_flat (FLAT=1): calib first 1/175 — stop_and_go f5 p210, a floor piece the camera had not seen the frame before: staying untestable (cost 1e9), a 22 px motion read the seen part -> 'gap' 1e9 -> moving. Fix (edge_vel5): staying not testable -> cannot tell (not moving, not still). Then calib **0/175**; edge gap 50/90/99 = 0.3/3.6/16.0 (99.9 % holds that untestable edge's 4e8, judged cannot tell). Test frames: 11/11 MOVES, same velocities (pulsing (2.38,1.25)). FLAT still off by default pending user.
- FLAT=1 now default in edge_vel5 / edge_calib4 (user, 2026-11-11). Tracker untouched. edge_calib4 gap stats skip untestable edges.

## 039c — edge_vel5 (corners + FLAT) on unseen seed 307 test worlds (edge_eval5, every 5th frame)
| world | target pieces truth-moving | judged moving | truth-still judged moving | vel err med/90% |
|---|---|---|---|---|
| slab_plain_slide | 75 | 69 (0.920) | 0/0 | 1.05 / 3.79 px |
| far_large_wood | 4 | 1 (0.250) | 0/0 | 0.61 px (n=1) |
| loom_tile | 27 | 21 (0.778) | 0/3 | 1.33 / 3.40 px |
Wrong frames: samples/design_039/errors_eval5_test307/ (15 png). Causes found (verbose f95 slab, f105 far):
- A still set too wide (no depth): slab f95 edges all ~-4.7..-5.1 (truth -4.64) but inside floor-to-infinity parallax -> cannot tell / STILL. Needs single-frame depth (step 2).
- B along-edge look-elsewhere on long straight edges: false minima -39.7 / +5.9 with tiny local sd become the seed edge; also the frequent wrong-vx piece in slab (-39.9, -28.5, 12.x).
- C occlusion edge (blue box left edge against nearer static yellow box) joined into the piece -> fake scale -0.11, top/bottom edges then vote 'stays'. Needs occlusion order (step 2).
- loom f160-175 truth ~1 px (centroid shift of a looming target, approximate) — borderline.
Tracker: far_large_wood locked 6.7 %: target in view only 52/180 frames; v5 is not in the tracker.
Speed (same results): CHI cached, uncovered grid one row at a time, per-piece edges/uncovered cached across shared-edge passes (PCACHE=1).
slab_plain_slide eval re-run: output line-for-line IDENTICAL, 6 same error pngs; 1848 s vs ~3600 s (about 2x). Remaining hotspot: V4.uncovered ~3.4 s/piece, build_edges ~2 s/piece.
- T-bar owner-unknown (TBAR=1, edge_vel5.tbar; now default OFF): an edge whose outside region's boundary runs on past its end (8 px, labels sampled 4 px each side, majority) neither sets motion nor votes.
  far f105 fixed (MOVES [-2.94,-1.53]), but the label band accepts bends up to ~27 deg: blue box bottom (side face bottom ~collinear), slab top strip's every edge, face-to-face edges flagged.
  Test frames 10/11 (walker f21 2nd piece -> STAYS; f17 front 7.28, f21 6.83); calib 2/175 false moving (plain_crossing f35 p112, f155 p140); eval307 slab 0.920 -> 0.667, far 0.25 -> 0.75, loom 0.778 -> 0.704. Not adopted. Drawings: samples/design_039/errors_eval5t_test307/
- T-bar v2 (TBAR=1, run u): no T where the bar region is floor (floor network's map, region mean > 0.5); a T edge sets no motion, votes only if it agrees. Calib 0/175; test frames 11/11, all as baseline except walker f17 front (10.02,0.34) -> (7.28,-0.11) (top and bottom edges T against a still box behind, running on along the side face's). eval307 (new 3-way eval): slab 69/75 (stays 5, cannot tell 1; object 34/35), far 3/4 (object 3/4), loom 20/27 (stays 4, cannot tell 3; object 13/17). loom f100 p215 newly missed: piece 227 below now judged moving, so p215's best edge (shared with it) set aside — shared-edge rule, not T.
- T-bar v3: a T edge that moves by itself while the bar region is not judged moving cannot be that region's -> owned. walker f17 back to (10.02,0.34)/(11.67,0.42); far f105 still MOVES (-3.08,-0.27). Full run (v) and TBAR=0 baseline with the 3-way eval (o) running.
- 3-way eval (edge_eval5 new counts), seed 307:
  | version | slab moves/stays/cannot (object) | far | loom |
  | TBAR=0 (baseline v5) | 69/5/1 (34/35) | 1/3/0 (1/4) | 21/3/3 (13/17) |
  | T-bar v3 (TBAR=1) | 69/5/1 (34/35) | 3/1/0 (3/4) | 21/3/3 (13/17) |
  T-bar v3 calib 0/175, test frames 11/11 identical to baseline. User then replaced the T test with a motion rule (edge_vel6).
- edge_vel6 (user rule 2026-11-11): an edge A shares with B that conflicts with A's motion from its edges not shared with B, and not with B's from its edges not shared with A, is B's (A hidden behind B, not deforming). No T geometry. edge_eval6 adds: still pieces touching the target (truth: >=95 % pixels unchanged with the target removed from the render) judged moving rate; drawing of moving verdicts off by > 3 px. Run: v6 suite + v5 through eval6.

### 2026-11-11 edge_vel6 (user's occlusion-by-velocity rule) vs v5, seed 307, same eval (edge_eval6)
| scene | v5 moves/stays/cannot (object) | v6 moves/stays/cannot (object) | still neighbours judged moving v5 → v6 | vel err median v5 → v6 |
|---|---|---|---|---|
| slab_plain_slide | 69/5/1 (34/35) | 69/5/1 (34/35) | 2/99 → 1/99 (f145 p105 fixed) | 1.05 → 1.29 px |
| far_large_wood | 1/3/0 (1/4) | 2/2/0 (2/4) f105 now [-2.73,0.16] vs truth [-2.78,0] | 1/8 → 1/8 | 0.61 → 0.39 |
| loom_tile | 21/3/3 (13/17) | identical | 13/83 → 13/83 | 1.33 → 1.33 |
Per-frame velocity changes (slab): f20 p76 [-9.12,0.09]→[-9.00,1.31] worse; f45 p117 [10.02,0.50]→[9.98,0.09] better; f125 p64 [-10.67,0.08]→[-10.50,0.05] better; f145 p114 [-9.22,-0.25]→[-9.16,0.38] worse (truth y ≈ 0).
Drawings: samples/design_039/errors_eval6_test307/ (v6), errors_eval6v5_test307/ (v5).
Loom still-neighbour false moving (13, same in v5 and v6) — checked 4 verbose (S/v6_loom*_p*.log):
- f100 p224, f110 p186: floor piece whose only measurable edges are its boundary with the moving box → the rule cannot fire (piece's own motion unknown), box edge becomes the floor's evidence.
- f100: the shared-edge passes oscillate ([215,224,227,238] ↔ []), never converge; result depends on which pass is last. f75 p219 STAYS in the stand-alone run but moving in eval → order dependence.
- f15 p22 (purple pillar, still): short pieces of its long straight left edge get along-edge velocities ±20–34 px with sd 0.1–0.8 (aperture not reflected in sd); sky piece 1 also judged moving.

### 2026-11-12 floor rule, option B (user): floor by default still; its edges still measured; in the occlusion rule a floor piece's (or neighbour's) own motion = still
- Checked first: target pieces with floor network mean > 0.5: 0 in seq037F11 (10 scenes) and test307; camo_wood_s303 3/65 (f20 p9 = the whole visible box, 0.63; heat map samples/design_039/floor_rule_camo/). Option A (floor → stays outright) would lose camo f20; under B camo f20 p9 MOVES [-5.36,-0.34].
- Eval (seed 307, edge_eval6, drawings samples/design_039/errors_eval6B_test307): slab 69/5/1 (34/35), far 2/2/0 (2/4), loom 21/3/3 (13/17) — same counts as v6. Still neighbours judged moving: slab 1/99, far 1/8, loom 12/83 (v6 13; only f100 p237 fixed).
- Velocity changes vs v6: slab f20 p76 y 1.31→0.09 (better), f45 p117 y 0.09→0.50, f125 p64 y 0.05→2.41 (worse), f150 p87 tiny; loom f75 p217 [-5.23,5.5]→[-5.59,11.31] (truth [-6.46,7.93]), f140 tiny.
- Why the floor rule fixed so little (verbose S/v6B_loom*.log): f135 p217 STAYS stand-alone but moving in eval (passes oscillate: [217,220] → [159,220,229]); f130 p122 a horizontal edge with along-edge v -19.2 px, sd 0.74 (aperture not in sd); f110 p186 a 6-7 px floor strip whose top edge picks up the box's edge 7 px away.
- Speed: occlusion-rule fits cached per frame (edge_vel6s.py): loom f100 120 s → 94 s, output identical.

## 2026-11-12 v6s plateau flattening (FLAT_ALONG=1) vs B, seed 307
| scene | moving pieces moves/stays/cannot | object | still nb judged moving | vel err med/90 |
|---|---|---|---|---|
| slab B | 69/5/1 | 34/35 | 1/99 | 1.29/3.79 |
| slab F | 66/8/1 | 33/35 (f10 lost) | 1/99 | 1.33/3.76 |
| far B | 2/2/0 | 2/4 | 1/8 | 0.39/0.57 |
| far F | 2/2/0 | 2/4 | 1/8 | 1.08/1.50 (f105 p9 -1.30 vs truth -2.78) |
| loom B | 21/3/3 | 13/17 | 12/83 | 1.33/3.5 |
| loom F | 19/5/3 | 13/17 | 10/83 (fixed f75 p219, f115 p184, f135 p217; new f100 p237) | 0.99/3.5 |
Lost: slab f10 p86,p88, f60 p100; loom f75 p217, f125 p161. Fixed: slab f125 p64 vel.
Test frames: walker f24 piece 2 MOVES -> STAYS (v 38.6 wrong); walker f21 piece 1 vel worse.
slab f10 cause: in B, p86/p88 were MOVES only via mutual "shared with moving piece -> abstain" (bug 2 circularity); F changes pass-1 so neither starts moving.
Not adopted yet.

## 2026-11-12 option A (ONE_PASS=1: one pass, no 'shared with moving piece' rule, undecidable shared edge = cannot tell), seed 307
| scene | version | moving pieces m/s/ct | object | still nb moving | vel err med/90 |
|---|---|---|---|---|---|
| slab | B | 69/5/1 | 34/35 | 1/99 | 1.29/3.79 |
| slab | A0 (no plateau) | 67/7/1 | 35/35 | 1/99 | 0.40/1.20 |
| slab | AF (plateau) | 63/11/1 | 34/35 | 1/99 | 0.43/1.21 |
| far | B | 2/2/0 | 2/4 | 1/8 | 0.39/0.57 |
| far | A0 | 3/1/0 | 3/4 | 1/8 | 0.16/12.36 (f75 p8 [15.5,-7] vs 1.78) |
| far | AF | 3/1/0 | 3/4 | 1/8 | 1.6/12.65 |
| loom | B | 21/3/3 | 13/17 | 12/83 | 1.33/3.5 |
| loom | A0 | 21/3/3 | 13/17 | 12/83 (fixed f100 p224,f110 p186,f115 p198; new f100 p237,f105 p251,f140 p193) | 1.48/3.4 |
| loom | AF | 21/3/3 | 13/17 | 10/83 | 1.36/3.9 |
A0 slab pieces lost vs B were mostly B's wrong-velocity 'moves' (f5 p144 -39.9, f50 p100 12.4, f75 p96 5.5, f115 p112 -15.1). New bad: slab f95 p91 -39.5 (truth -4.6), far f75 p8, loom f135 p159 [-4.5,0.3].
Plateau on top of A: slab f10 p86/p88, f40 p83, f130 p100 -> STAYS; loom f75 p217 vel fixed, 2 still nb fixed; far f105 p9 worse.

## 2026-11-12 step 1 (edge_vel6s: ONE_PASS + edge_geo shape corners + straight untextured edges across-only + corners dropped where another piece's edge cuts), seed 307
| scene | moving m/s/ct | object | still nb moving | vel err med/90 |
|---|---|---|---|---|
| slab | 48/27/0 (A0 67/7/1) | 33/35 (A0 35/35) | 0/99 (A0 1/99) | 0.40/1.04 (A0 0.40/1.20) |
| far | 3/1/0 | 3/4 | 0/8 (A0 1/8) | 0.13/0.32 (A0 0.16/12.36) |
| loom | 22/4/1 (A0 21/3/3) | 15/17 (A0 13/17) | 9/83 (A0 12/83) | 0.94/2.43 (A0 1.48/3.4) |
Test frames: walker f21 front STAYS (148 moves vs 167 stays), f24 side cannot tell; others MOVES.
slab losses: mostly the thin top face (4-8 px strip: wavy outline -> spurious corners, curved bits keep 2-D along evidence) and front faces where the greedy fit starts from short end edges with scale -0.019, so the long straight edges (across-only) conflict narrowly (15.2/15.3 vs 13.8) and then vote 'stays' (f30 p88).
walker f24 front: left edge shared with box 37 'cannot tell' because 37's own fit says 'moves' (its bottom edge borders the walker's moving shadow 157, and a textureless vertical edge gap 10.9) -> neighbour's motion needs its own ownership step.

## 2026-11-12 step 2 (edge_vel6t: corners join after ownership, edges not cut beyond floor/sky or alike regions, trimmed joint fit, one-level neighbour ownership), seed 307
| scene | moving m/s/ct | object | still nb moving | vel err med/90 |
|---|---|---|---|---|
| slab | 47/27/1 (step1 48/27/0) | 32/35 (33/35) | 0/99 | 0.40/1.04 |
| far | 3/1/0 | 3/4 | 0/8 | 0.23/0.50 (0.13/0.32) |
| loom | 24/2/1 (22/4/1) | 15/17 | 10/83 (9/83) | 0.67/3.0 (0.94/2.43) |
slab: f30 p88 fixed, f60/f35 gained; f70 and f85 lost (both pieces STAYS); thin top faces still the bulk of misses. Test frames: walker f21 front STAYS, f24 front cannot tell (as step 1).

## 2026-11-12 v7 (edge_vel7: frame-wide ownership solver from floor/sky anchors outward, user's procedure; hidden-then pixels left out; verdict = solver motion), seed 307
| scene | moving m/s/ct | object | still nb moving | vel err med/90 |
|---|---|---|---|---|
| slab | 65/8/2 (step2 47/27/1, A0 67/7/1) | 34/35 | 0/99 | 0.55/2.33 |
| far | 4/0/0 | 4/4 | 3/8 (f75 p1, f105 p1, f105 p6) | 1.23/4.84 |
| loom | 25/1/1 | 15/17 | 2/83 (f100 p222, f110 p210) | 0.96/2.80 |
Test frames: all 11 pieces MOVES: walker f17 (10.12,0.35)/(10.98,0.26), f20 (10.03,0.25)/(10.09,0.34), f21 (8.31,-0.93)/(8.14,-1.42), f24 (9.49,-0.23)/(9.29,-0.50); carpet (-7.52,-0.5); tile_fast (3.03,3.72); pulsing (2.49,1.41).
Bad velocities: slab f5 p144 -4.48, f50 11.6 (truth 9.28), f90 p67 (17,4.7), f130 p100 -36, f160 p85 (-1.7,2.7); far f75 p8 8.0 (1.78); loom f75 p215/p217 y (-1.7/0.3 vs 7.9).

## 2026-11-13 v7L (edge_vel7 + STILL_LOCAL each edge's still set at its own place + STILL_AFFINE still with each end at its own depth + STRAIGHT_TRIM straight test without the corner points), seed 307
| scene | moving m/s/ct | object | still nb moving | vel err med/90 |
|---|---|---|---|---|
| slab | 62/13/0 (v7 65/8/2) | 34/35 | 0/99 | 0.55/1.67 (v7 0.55/2.33) |
| far | 4/0/0 | 4/4 | 0/8 (v7 3/8) | 0.57/8.32 (v7 1.23/4.84; f75 p8 now (7.5,9.96)) |
| loom | 24/2/1 (v7 25/1/1) | 15/17 | 2/83 (f100 p222, f110 p210) | 0.90/2.98 |
Causes fixed (far): f75/f105 sky p1: piece-centre still set (far end differs 11 px / 1.5 px over the sky); f105 p6 crease: corner points in the straight test (-10 sd) -> 2-D strip -> noise along; and still allowed translation only while the best fit had growth/turn (a still edge above the floor turns after floor alignment).
slab new misses (STAYS): f5 p144 (was -4.48), f30 p82 (thin red top), f70 p86, f115 p112, f160 p85 (was bad), f120 p136; gained f155 p72 (vy 7.31 bad), f175 p90 (13.17 bad). Better: f50 9.9 (11.6), f90 p69. New bad: f55 p108 1.96 (9.54), f165 p105 6.74.
loom: f75 p215 fixed (-6.95,6.35), p217 STAYS; f100 p215 now (-1.15,0.07) bad; f125 p161 (-6.96,-11.42) bad.
Test frames: all 11 MOVES; walker f24 second piece 12.23 (v7 9.29), f17 second 12.39 (v7 10.98).
Time: 57 min (v7 52 min).

## 2026-11-13 v7C (v7L + ALONG_CONT: along-edge say continuous = bend share max(0,1-var(c)/c^2) x boundary + texture share max(0,1-dof/chi) x strip, read about tau*(u); solver drops directions with sd > 1 px; uncovered side lazy), seed 307
| scene | moving m/s/ct | object | still nb moving | vel err med/90 |
|---|---|---|---|---|
| slab | 55/19/1 (7L 62/13/0) | 34/35 | 0/99 | 0.55/1.25 (7L 0.55/1.67) |
| far | 4/0/0 | 4/4 | 0/8 | 0.51/8.26 (f75 p8 still (7.5,9.96)) |
| loom | 24/2/1 | 15/17 | 3/83 (+f100 p224) | 0.72/2.30 (7L 0.90/2.98) |
slab fixed: f30 p82 (-6.59), f130 p100 (-10.46), f165 p105; bad velocities now STAYS: f55 p108, f90 p67, f175 p90; new misses f50 p100, f75 p96, f135 p82, f145 p110; new sign errors f35 p80 (-1.59,3.93) truth 8.36, f140 p101 +10.78 truth -9.77; f45 p114 16.66 (9.79).
loom fixed: f100 p215 (5.1,-2.35), f125 p161 (-0.6,-4.74); new bad f110 p225 vy -18.66.
Test frames all MOVES; walker f21 (7.49,-4.06)/(8.3,-3.88) (7L (8.44,-1.67)/(8.28,-1.25)).
Time: slab 33 min, total 55 min (7L 57).
- 2026-11-16 r8motion (slim still/moving from regions8 whole-outline matching, numba) vs baseline 039, fresh seed 309 (never used; 6 worlds):
  baseline 039: walker 88.3/87.2/0, rival 98.3/98.3/0, camo 98.3/97.2/0, capsule 89.4/89.4/0, cylinder 98.3/96.7/0, stop_and_go 98.3/98.3/0 -> mean 95.2/94.5/0, 0 wrong-direction frames.
  +r8motion: walker 88.3/87.2/0, rival 8.9/5.6/154, camo 98.3/89.4/0, capsule 83.9/0.0/135, cylinder 95.0/77.8/5, stop_and_go 98.3/97.8/0 -> mean 78.8/59.6/294, 155 wrong-direction frames (rival f21-).
  Not adopted. Causes: shaded ball split into pieces whose outlines change (f21 no moving region; round piece "not unique" by a rotation rival the outline cannot show); capsule never followed by region (blob lock, region look unlike memory; f80 judged still by depth); floor seam strip merged into the cylinder region; camo box face merged with same-colour floor. Errors: samples/design_039/errors_fresh309R8.
- 2026-11-16 realistic indoor rooms (realistic_worlds.py: procedural textures, furniture, window+lamp lights, drift), seed 310, baseline 039 only:
  room_wood_ball 98.3/98.3/0, boxes_tile_cardboard 93.9/89.4/3, bedroom_carpet_walker 87.2/68.3/3, hall_wood_window 98.3/97.2/0, office_grey_clutter 98.3/87.8/11, kitchen_tile_exposure 82.8/82.2/0 -> mean 93.1/87.2/17; 0 wrong-direction frames.
  Still things of the same texture pulled into the target's mask (cardboard pile, books pile), shadows pulled in (walker), slow white box lost in front of white cabinets. Seed 310 = development; final comparison on seed 311. Errors: samples/design_040/errors_real310TF.
- 2026-11-16 Blender (EEVEE, blender_bridge.py) eye, realistic rooms, seed 311 (development):
  baseline 039: 89.9/52.4/228, wrong-dir 6 (MuJoCo rooms seed 310: 93.1/87.2/17). Pulled in: same-coloured still things (cabinet, cardboard, books), floor plank strips parallel to the motion (aperture), soft shadow/AO around the target.
  +strictjoin (touching piece, motion not told: no colour fallback): 91.9/58.1/75, wrong-dir 2; frames extra>25% 291->128 but cover<60% 135->251 (patterned ball's small pieces, untestable, no longer join).
  +strictjoin2 (only pieces tested on >= MIN_TEST own px and not told refused): 90.0/59.2/142, wrong-dir 5; extra 194, cover 164. Errors: samples/design_040/errors_blend311{TF,SJ,SJ2}.
- 2026-11-16 speed for the robot. Profile (baseline 039, wood_circle): layer_regions 173 of ~210 ms/frame (82 %); flow 17, still test 10, networks 8 (90x160 input), background 7.
  Half resolution (VS_SCALE=0.5, pixel constants not scaled): 3.5x faster (244->69 ms tuning worlds, 414->119 rooms) but 96.4/96.2/0 -> 76.7/72.9/276 (wrong-dir 178: pulsing_light_circle) and rooms 93.1/87.2/17 -> 69.1/57.1/70; late first locks (travel thresholds in px).
  Fovea (flag roi: while tracking, regions only in _track's own window; whole picture every 5th tracked frame): tuning worlds 96.4/96.2/0 unchanged at 127 ms (from 244); rooms 310: 92.8/82.9/82 wrong-dir 11 at 189 ms (from 414/93.1/87.2/17/0): kitchen (glossy reflections, white cabinet in the window), boxes f171-177 jumped to the next box. Errors: samples/design_040/errors_roi_real310TF.
- 2026-11-16 roi (crop window, whole-picture unit/still/area) + regionevery (regions measured every 3rd tracked frame, carried between), MuJoCo rooms x seeds 310/320/321 (320, 321 now used for development):
  baseline 039 (A) 89.8/84.6/153 not-object/77 wrong-dir; B 83.3/74.2/392/173. Tuning worlds A 96.4/96.2/0/0, B 96.3/94.9/5/1. Not adopted. The baseline itself varies much by seed in the rooms (boxes s320 58/54/71/49). Errors: samples/design_040/errors_spd_realB.
- 2026-11-16 speed on the M1's efficiency cores (taskpolicy -c background; proxy for the RK3566's Cortex-A55, robot est. x1.5-2), tracker_ms median:
  baseline 039: wood_circle 1186 ms (P-core 215), boxes room 2810 ms (P-core 421) -> robot est. 1.8-5.6 s/frame (0.2-0.5 fps).
  roi 586 / 1884; roi+regionevery 340 / 1414; half resolution 284 / 846 ms -> robot est. 0.4-2.8 s/frame. E-cores are 5.5-6.7x slower than P-cores here.
  The current Python pipeline cannot run online on the robot at 10-15 fps (needs ~20-50x); online must be a lean pipeline (budget ~50-65 ms on E-cores), the present pipeline fits only as the offline teacher during rest (~2-6 s/frame on the robot).
- 2026-11-17 design 041 step 1, online lite tracker (lite_tracker.py, LITE=1 in track_sim; LK points + aligned frame difference + baseline 039's rules):
  wood_circle s300 (development): points only 52.8/37.8/88 (points slide onto the ball's shadow); + colour model (p(c|it)/(p(c|it)+p(c|around)) > 1/2, in the reach window, unknown when the blob reaches the window's inner edge) 92.2/84.4/8;
  epipolar moving test without the translation's error 61.7/53.9/63 (still green ball taken as moving), with it propagated 92.2/84.4/8; camera = sensors' step + 4-number similarity 96.1/90.0/1; + 3-number rotation (Gauss-Newton) with the colour learnt from its own blob 20/14/103 (grew into a yellow box: self-confirmation) -> its own colours fixed at the lock, around it updated: full homography 94.4/84.4/14, similarity 96.1/88.9/2, rotation 95.6/91.7/4 (kept).
  All 40 (P-cores, 3 in parallel; rooms partly, disk full): tuning 59.4/50.7/189 (baseline 96.4/96.2/0), held-out 39.2/32.4/748 (95.3/94.5/0), rooms ~0 except hall (73/93). Failures: plain deforming things outlined as one edge strip (walkers, boxes), lost target coasted and the head followed it to the floor (pulsing_light_wood), white ball on carpet never a candidate (no corners), rival_on_wood took the green ball. Errors: samples/design_041/lite_*.png. Results data/lite041_{seq,held,real}.
  + colour regions (edges beyond chi2(alpha,6) of the window's median gradient; a region is its when 'moves with it' tells its own pixels better than 'still' by chi2(alpha,1) noise units) for the outline at the lock and when the colour cannot tell; + edge points (strongest gradient) in changed blobs: walker_on_wood 0/1.7/61 -> 95.0/96.7/1, wood_circle 98.3/96.7/1. All 40 rerun: data/lite041b_*.
- 2026-11-17 disk full (427 MB free; the room runs crashed saving, not memory). User approved deleting data/roi_seq039TF, roi2_seq039TF, roi3_seq039TF, spd_realB, spd_realC, spd_seq039B, half_seq039TF and the scratchpad lite test runs -> 17 GB free. Scores above stay valid.
- 2026-11-17 lite tracker (colour regions + edge points + RANSAC-then-rotation camera) on M1 E-cores, one run at a time: wood_circle median 64 ms (p90 85), boxes room 65 (89); parts: camera 15-21, change 6-10, candidates 12-16, target 14-20 -> robot est. 95-130 ms/frame on one core (7-10 fps). Robot survey (repo docs): thermal throttle ~95 C (duck detector unthrottled hit it; 2 Hz -> 63 C), NPU 0.8 TOPS, yolo11n 320 ~0.8 GMAC 25.7 ms p50. Budget draft: debug/design_042/full_loop_budget.md.
- 2026-11-17 design 042 step 1: datagen.py (training scenes, labels from the TRUTH per the user; seeds >= 1000; the 40 evaluation runs never used): random room / floor / walls / 3-10 still things (15 % in the target's colour) / lights (30 % drifting); target of random shape, look, path (line, circle, waypoints, stop-and-go, approach), 0.05-0.8 m/s, 35 % of boxes deforming, 10 % lifted; 40 % a second mover; the robot's trunk stands / walks / turns with a gait (bob, roll, pitch); head follows the target with a wandering aim error or looks around. Labels at 180x320: sky / moving solid / floor / still / robot, + moving light (pixels other than the movers that change by > Z(alpha) sqrt(2) noise when the movers are taken away). Sensors: rotation from sensor_model (median error 0.1 deg vs truth), translation truth + odometry error (GUESS 10 % + 1 mm). Pilot 1000-1004: 39 s and 8 MB per scene; moving pixels 0.3-1.2 % of the frame; target visible 52-93 %. Previews data/datagen_pilot/pilot_all.png.
- 2026-11-17 design 042/043 nets (truth-labelled sim scenes 1000-1139, evaluated on the 40 runs never trained on; IoU tuning / held-out / rooms):
  A (90x160 w8, 0.20 GMAC, dense): AP 0.58 / 0.67 / 0.84, IoU 0.38 / 0.47 / 0.59, light taken 8 / 4 / 2 %; + colour-region refine (user's idea: fill colour regions whose border the net calls moving): 0.33 / 0.41 / 0.44 (recall up, false seeds blown up to whole regions: still boxes, shadows; walker 0.06 -> 0.66).
  Ab (same size + boundary kind + ownership heads, design 043): dense AP 0.67 / 0.61 / 0.85, IoU 0.45 / 0.45 / 0.55, light taken 1.6 / 0.4 / 1.6 %; ownership fill with thick edges 0.23 / 0.29 / 0.31 (shaded balls became one edge band), with thin edges (per-channel Canny, one level at chi2(alpha,2) of the median, no hysteresis) 0.43 / 0.39 / 0.23 (recall 0.93 / 0.84 / 0.72, precision 0.44 / 0.43 / 0.30: still things next to the target taken for its outline). Fill 3-4 ms (P-core, Python). Votes at equal priors (calibrated: almost no votes). Errors: samples/design_042/netA*, netAb_fill*.
  C (180x320 w8, 0.80 GMAC, dense): AP 0.69 / 0.56 / 0.88, IoU 0.46 / 0.41 / 0.59, light taken 8.8 / 8.1 / 3.8 % (resolution alone: no steady gain).
  Bb (90x160 w16, 0.80 GMAC, + boundary heads): AP 0.85 / 0.73 / 0.92, IoU 0.60 / 0.52 / 0.66, light taken 1.4 / 0.8 / 1.2 %; region refine 0.46 / 0.52 / 0.53; ownership fill 0.41 / 0.44 / 0.26. Best so far: width beats resolution at the same cost; dense output used as is. Worst: walker_on_tile (checker tiles + strong reflection, IoU 0.13), still things next to the target (wood_circle f123). Cb (180x320 boundary) stopped: 49 min/epoch. Errors: samples/design_042/netBb_*.png.

## 2026-11-18 baseline 039 at 7.5 fps (SIM_FPS=7.5, tracker counts scaled to the same seconds), 40 runs
lock/outline/not-object: tuning 96.4/96.2/0 -> 87.7/87.6/38; held 95.3/94.5/0 -> 69.4/68.5/260; rooms 89.1/83.8/170 -> 88.5/85.2/57.
Most runs lose ~1.6 points (first lock one frame later). Failures: rival_on_wood s303/s304 0 (locks green rival first, never switches to red);
stop_and_go_wood_s304 2.2 (f5 lock slides off, head spins); pulsing_light_wood_s300 34.4 (f42 mask jumps onto floor);
bedroom_s320 25.6 (f33 jumps into table). Images samples/design_042/fps75_*.png. Common cause: twice the per-frame jump.
## 2026-11-18 net tracker fixes (netBb2): unmeasured blob (<3 LK points) cannot trigger a switch; Runner mask = argmax of bilinear class p at full res.
## 2026-11-18 D'b (w24 90x160 + boundary, 1.78 GMAC; resumed at epoch 8 without optimiser moments), eval last (epoch 14, val outline AP 0.642)
AP tuning/held/rooms 0.70/0.56/0.82 (Bb 0.85/0.73/0.92); IoU 0.49/0.35/0.60 (Bb 0.60/0.52/0.66); light taken 5.1/7.3/2.2 % (Bb 1.4/0.8/1.2). Worse than Bb at 2.2x compute: not adopted.
## 2026-11-18 7.5 fps failures, check: baseline 039 already seeds LK with the sensors' prediction (flow_parsing, scene_tracker) - the lite/net tracker's unseeded LK is not the cause there.
Each failure is a different decision: pulsing_light_wood f42 switch@223,318 to a false region (est 3.1 m/s vs true 0.36); bedroom_s320 f33 region jump (est 1.13 vs 0.17);
stop_and_go_wood_s304 locked at f3 on a partial region (cover 0.14), the follower then drifted; rival_on_wood never switches from the green rival to red. Not pursued further now.
## 2026-11-18 net tracker: LK of the background and of the blobs started at the sensors' prediction (capsule_carpet_s303: still box residual 13.4 -> 0.3 px/frame; lock 15.0 -> 23.3). Batch netBb3.
## 2026-11-18 CORRECTION (user): the "7.5 fps" test halved the CAMERA rate (SIM_FPS=7.5: no in-between frames, 3 sightings = 0.4 s, twice the step).
The user's question was a decision every 2nd frame on 15 fps evidence (3 consecutive 15 fps frames = 0.2 s) - not tested yet. The net tracker has the same flaw: hits counted per net frame (every 2nd).
## 2026-11-18 metric rules (user): frames count only while the target's own motion is 1 < px/15fps-frame <= 30 (shift with camera held + growth, hypot);
switching late / not switching from a correctly locked slower mover are not failures (rival worlds: the rival counts as a target, its outline scored on its mask).
Script debug/design_042/jobs/compare2.py. Recomputed: baseline 039 15 fps 98.7/98.2/91.8 lock (tuning/held/rooms);
camera at 7.5 fps 94.8/90.9/91.7; netBb2 82.7/68.4/82.5 (outline 42.3/37.3/67.5).
## 2026-11-18 compare2 counted frames made view-independent (own motion from world positions as seen from the camera position; a lost target looked away from still counts).
Recomputed lock (tuning/held/rooms): baseline039 97.2/95.6/90.3; camera-7.5fps 88.5/86.2/89.7; netBb2 71.8/63.0/78.9; netBb3 69.9/63.3/78.6 (plain_crossing 49 -> 1.7: the target's own LK unseeded, the backward check unseeded).
Fix: backward LK seeded with the start points; the target's LK seeded with camera step + its last motion (plain_crossing 1.7 -> 84.4 single run). Batches netBb3b, then netBb4b (+NET_MID), then E-core timing. netBb4 (stopped at start) superseded.
## 2026-11-18 netBb3b (all LK seeded) / netBb4b (+NET_MID in-between evidence), compare2 lock/outline/not-object (tuning; held; rooms):
netBb2 71.8/37.5/482; 63.0/34.7/613; 78.9/65.0/524
netBb3b 75.3/40.4/447; 63.2/32.6/662; 78.6/64.8/581
netBb4b 82.2/42.8/379; 63.4/33.1/666; 81.5/67.6/516   (baseline 039: 97.2/97.0/0; 95.6/94.9/0; 90.3/85.6/170)
Worst netBb4b: walker_on_tile 9-16, capsule_carpet 25, bedroom 43-54, pulsing_light_wood 57, walker_on_wood 61; carpet_rolling outline 0 (ring).
## 2026-11-18 E-core timing (taskpolicy -c background), netBb4b, room_wood_ball_s310, median ms:
net frame: pre 0.8, camera 12.0, cands 20.3, target 20.8 (= ~54) + net CPU around it: input 1.6, output to full size 11.0 -> ~67
in-between frame: pre 1.0, camera 13.5, cands(mid evidence) 4.9, target 6.6 -> ~26.  Per 2 frames ~93 ms E-core -> robot x1.5-2 ~140-186 ms vs 133 ms budget (15 fps).
## 2026-11-18 speed-ups with the same result (room_wood_ball_s310, capsule_carpet_s303: 0 frames differ from netBb4b):
net output carried to full size only around p(moving) >= 1/5 (+1 net px, 1-px margin windows); corner search on the mask's box (+8 px);
in-between frame: all candidates' points and the target's in one LK call. (LK pyramid sharing: not possible in Python's OpenCV - for the port.)
E-core median ms: net frame 0.5 pre + 9.5 camera + 11.5 cands + 11.8 target + net CPU 1.3 in / 2.9 out = ~37.5 (was ~67);
in-between 0.6 + 9.4 + 4.2 + 1.9 = ~16.2 (was ~26). Per 2 frames ~54 ms E-core (was ~93) -> robot x1.5-2 ~81-108 ms vs 133 ms budget.
## 2026-11-18 Rust LK benchmark (vision-sim/rust/lk_bench, plain Rust, no deps; Rust 1.100 installed via rustup)
Agrees with OpenCV LK (15x15, 2 levels, seeded, fwd-bwd < 1 px): same keep/drop on 96.8% of 14995 points, kept by both median diff 0.0006 px, 97.8% within 0.1 px.
260 points fwd+bwd per frame, room_wood_ball_s310 frames: P-core Rust 0.80 pyramid (once) + 3.68 LK = 4.5 ms vs OpenCV single thread 3.3 ms (4 pyramid builds);
E-core (netBb5 batch running alongside) Rust 3.5-3.7 + 14.4-15.1 = 18-19 ms vs OpenCV 13.5-14.8 ms. Per point Rust f32 ~1.9x slower than OpenCV's int16 NEON;
pyramid sharing wins at tracker scale (~3 LK pairs/frame, ~540 point-calls): est. E-core OpenCV ~27 ms vs Rust ~19 ms; Rust with int16 SIMD est. ~12 ms.
## 2026-11-18 Rust LK i16 fixed point (rust/lk_bench/src/fixed.rs): agrees with OpenCV (same keep/drop 97.0%, kept-by-both median diff 0.0000 px, 97.8% < 0.1 px).
P-core: pyramid 0.64 + LK 2.65 = 3.3 ms (f32 4.8; OpenCV 1 thread 3.3 incl. 4 builds). E-core (batch running alongside, noisy): 3.0 + 12.7-14.3 = 15.7-17.4 ms (f32 18.3; OpenCV ~14).
16-column window padding: no gain measured. Cross-compiled: static aarch64-unknown-linux-musl binary (570 KB, rust-lld, target-cpu=cortex-a55), not run on a board yet.
## 2026-11-18 robot speed factor rechecked: no usable A55 CPU timing in the microduck repo (duck-bench 20.7 ms CPU mixes letterbox + NPU wait + decode, not split).
Public Geekbench 6 single-core: RK3566 ~180-205 vs M1 P-core ~2300-2400 -> A55 ~12x a P-core; our E-core (background QoS) runs ~4-4.5x slower than P -> robot ~ E-core x2.5-3 (was guessed x1.5-2).
Net tracker after speed-ups: ~54 ms per 2 frames E-core -> ~135-160 ms on the robot vs 133 ms budget (15 fps), before the Rust port.
## 2026-11-18 ROI (NET_ROI, netBb5) vs netBb4b, compare2 lock/outline/not-object: tuning 80.0/42.8/399 (82.2/42.8/379); held 63.6/32.7/688 (63.4/33.1/666); rooms identical.
wood_fast_s300 80.8 -> 59.1 (lost at f72 in both; without ROI back on the target at f74, with ROI not until f111).
E-core office_grey_clutter_s310 net-frame candidates 6.1 ms off / 6.7 ms on (no saving: after the speed-ups the stage is fixed cost). ROI NOT adopted.
## 2026-11-18 walking one-colour figure (design 039 record_figure.py), seed 309, scored on the WHOLE figure (the recorder's mask_extra/cover use the torso only - wrong for this world):
lock on figure / outline / median extra, cover:  base039 plain 92.7/89.1/0.00,0.93  tile 97.0/95.2/0.00,0.94
net (Bb+MID+ROI) plain 90.4/43.3/0.20,0.65  tile 87.8/35.1/0.18,0.55;  net+refine plain 77.1/53.5/0.22,0.84  tile 89.2/51.4/0.23,0.84.
## 2026-11-18 design 044 trim (offline, debug/design_044/trim_test.py, 7 frames each, IoU with truth on the target's blobs):
net / add(Canny regions) / trim(Canny + drop still regions holding < 1/2 of the target's net pixels): carpet_rolling 0.68/0.68/0.88; walker_on_tile 0.15/0.87/0.89;
capsule_carpet 0.83/0.85/0.96; room_wood_ball 0.73/0.67/0.72 (without the < 1/2 guard 0.55: ball merged with a dark red wall through an edge gap). Sobel (refine's) edges worse.
## 2026-11-18 netBb6 = netBb4b + design 044 target outline (NET_REFINE=2, boundary.target_outline), compare2 lock/outline/not-object:
tuning 79.8/64.3/425 (4b 82.2/42.8/379); held 57.3/37.3/845 (63.4/33.1/666); rooms 80.5/65.2/623 (81.5/67.6/516).
Outline up where the net's mask was the problem (carpet_rolling 0 -> 82, wood_fast 7 -> 77, stop_and_go_wood 4 -> 59-61, walker_on_tile 5-7 -> 20-31, hall_wood_window 63-66 -> 80-83);
lock down: camo_wood 97 -> 66-70 (f130 the still white box beside the target joined the mask, f134 the lock moved onto it), rival_s304 89 -> 65, boxes_tile 97 -> 88-92, room_wood_ball_s321 84 -> 67.
Figure (whole figure): net4b plain 94.3/50.3, tile 91.9/33.8; nettrim plain 86.6/82.8, tile 89.2/66.9 (base039 92.7/89.1, 97.0/95.2).
## 2026-11-18 netBb7 = netBb6 + target is ONE connected region (NET_CONNECTED, user), compare2 lock/outline/not-object:
tuning 83.9/70.3/319; held 70.9/54.0/560; rooms 85.1/69.7/513  (4b: 82.2/42.8/379; 63.4/33.1/666; 81.5/67.6/516) - best net tracker so far.
rival 63/89 -> 97/94, capsule 25 -> 45-62, room_wood_ball 79-84 -> 91-93, office 88-89 -> 91-96; still weaker than 4b: camo_wood 97 -> 70-74, cylinder_tile_pulsing outline 48-50 -> 41-42.
Figure (whole): netconn plain 94.3/77.1, tile 90.5/58.8 (net4b 94.3/50.3, 91.9/33.8; base039 92.7/89.1, 97.0/95.2).
## 2026-11-18 camo_wood after netBb7: the region taken was the still white box's PLAIN front face (no corners inside), next to the brown target (brown target merged with brown floor).
Veto by the region's own LK motion (NET_VETO): camo_wood_s303 70.1 -> 66.7, walker_on_tile_s304 54.2 -> 24.0 - not adopted (plain faces have no points; the walker's own faces vetoed).
Span rule (NET_SPAN, user one-object rule: a region newly touching joins only once seen moving with it): taken only if >= 1/2 inside the box spanned by the target's net pixels or the carried target:
camo_wood_s303 70.1 -> 78.2, walker_on_tile_s304 54.2 -> 33.5 (single runs). Full batch netBb8 + figure netspan running.
## 2026-11-18 netBb8 = netBb7 + span rule (NET_SPAN): lock/outline/not-object tuning 85.0/77.2/233; held 72.6/59.6/415; rooms 86.7/72.2/410 (netBb7 83.9/70.3/319; 70.9/54.0/560; 85.1/69.7/513). NEW BEST net tracker.
Up: camo_wood 70/74 -> 78/97, stop_and_go_wood_s304 62 -> 98, cylinder outline 41 -> 63-64, pulsing_light_circle outline 66 -> 87, hall_wood_window_s310 82 -> 95.
Down: walker_on_tile 29/54 -> 12/34 (both versions lock first on the still box's false net blob at f14 and only drift onto the walker at f48; outline flickers), rival 97/94 -> 86/84.
Figure (whole): netspan plain 94.3/78.3, tile 91.9/75.0 (netconn 94.3/77.1, 90.5/58.8; base039 92.7/89.1, 97.0/95.2).
Flags of the best: LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1.
## 2026-11-18 E-core timing of the best (netBb8 flags), room_wood_ball_s310, median ms:
net frame: pre 0.8, camera 11.4, cands 7.5, target 31.2 (was 11.8: + design 044 outline, connectivity, span), net CPU in 1.7 / out 5.2 -> ~58 (was ~37.5)
in-between: pre 1.0, camera 12.9, cands 4.7, target 1.8 -> ~20.4. Per 2 frames ~78 ms E-core (was ~54) -> robot x2.5-3 ~195-235 ms vs 133 budget.
P-core profile of boundary.target_outline on a 209x204 window: 3.6 ms, of it the per-channel gradient median (np.partition) 1.2 ms, Canny 0.35, own numpy 1.15.
## 2026-11-18 design 045 diagnosis (debug/design_045/false_moving.py, Bb on the 40 runs, every 3rd frame): share of still pixels the net calls moving
still things' edges within 15 px of a mover 35.1%; edges farther 4.3%; insides 0.7%; floor reflections 0.19%; floor 0.38%; sky 0.
Not driven by the camera's turn (edge_far 4.5 / 4.1 / 3.3% at <1, 1-3, >3 deg/frame); camera translation is small (median 0.8 mm/frame).
Worst far-edge runs: capsule_carpet 9.7-9.8%, kitchen_tile 8.9-9.4%, wood_circle 8.6%, camo_wood 8.2%.
=> the datagen already has still things + walking/turning; "more parallax data" is not the fix. Near-mover edges: covered/uncovered background (handled by the outline trim + connectivity).
## 2026-11-18 E-core timing, machine idle, back to back (room_wood_ball_s310, median ms):
netBb4b: net frame 0.55 + 9.7 + 6.9 + 11.6 + net CPU 1.4/3.8 = ~34; in-between 0.65 + 10.0 + 4.4 + 1.6 = ~16.7; per 2 frames ~51 -> robot x2.5-3 ~127-153
netBb8:  net frame 0.66 + 10.7 + 7.1 + 34.8 + 1.6/4.1 = ~59; in-between 0.87 + 11.7 + 4.8 + 1.9 = ~19.3; per 2 frames ~78 -> robot ~195-235 (budget 133). The outline step costs ~23 ms E-core per net frame.
## 2026-11-18 walker_on_tile f15 false lock cause: the still box's plain dark face blob (no own points, measured=False) had its centre jitter +-1 px/frame; travel summed path length (8.1 px in 7 sightings) -> proven. Fix NET_DISP: travel = net displacement from first sighting, camera carried. Batch netBb9 running.
## 2026-11-18 netBb9 = netBb8 + NET_DISP: tuning 84.9/77.1/235; held 72.7/59.2/421; rooms 83.4/69.6/519 (netBb8 85.0/77.2/233; 72.6/59.6/415; 86.7/72.2/410).
Most runs identical. walker_on_tile_s303 11.7 -> 16.8 (first lock now the walker at f26, the still box no longer taken; lost again f32);
hall_wood_window_s320 94.8 -> 50.0: f8 locks a still grey box's edge blob (no own points) whose centre drifted one way as the camera turned -> net displacement >= 8 px too. bedroom_s320 58 -> 45.
=> both path and displacement of an UNMEASURED blob's centre can look like motion. Not adopted alone.

## netBb10 = netBb8 + NET_PATCH (2026-11-18)
Blobs with < 3 corner points measured by one LK window over the whole blob box (+8 px each side), seeded by the camera step, forward-backward < 1 px; else unmeasured.
compare2 lock/outline/notobj: tuning 85.1/77.6/201 (8: 85.0/77.2/233); held 72.9/59.6/411 (72.6/59.6/415); rooms 84.8/70.8/430 (86.7/72.2/410).
Figure (whole): plain 94.3/78.3 (same), tile 93.0/68.2 (netspan 91.9/75.0).
Up: walker_on_tile_s304 33.5->54.2, bedroom s310 44->64, s321 54->64, carpet_rolling 84.6->91.1, hall_s320 fine (93.6).
Down: hall_s310 94.8->61.0, hall_s321 81.4->61.0, capsule_carpet_s303 63.7->42.5.
hall_s310 cause (samples/design_046/netBb10_hall_s310_delay.png): the patch measured a still grey box correctly (~0.02 px/frame), but the acquisition's
"moving with the fastest" tolerance (3 + 0.4 x 4.3 = 4.7) took the still box as moving with a ball at 4.3 px/frame; higher in the picture it was chosen
and never proven -> lock delayed f10 -> f38. In netBb8 the box's false centroid speed happened to differ enough. Fix: NET_ALIKE (user approved) -> netBb11.

## netBb11 = netBb10 + NET_ALIKE (2026-11-18)
"moving with the fastest" requires own speed > STILL_PX. tuning 85.1/77.6/201; held 72.7/59.3/417; rooms 87.9/73.4/414. Figure plain 94.3/78.3, tile 93.0/68.2.
hall s310 80.8 (f118-142 lock moves to still box when the ball passes it: merged blob, median ~0), s321 86.0; capsule_s303 42.5.

## netBb12 = netBb11 + NET_SPLIT=1 (2026-11-18/19)
Blob continuing a moving parent: points split nearer parent flow vs still; pixels by nearest point (Voronoi).
tuning 81.6/75.1/265; held 76.7/63.9/291 (camo_s303 95.4, walker_tile_s303 29.1); rooms 81.4/68.6/515 (bedroom_s321 0.0, boxes_s310 61.5). Figure plain 94.3/79.0, tile 93.0/63.7.
boxes_s310 cause: occlusion-edge points (-4 px/frame) joined the 'still' group, its median -2 -> the 'still' part took the mover's history next net frame.
bedroom_s321: first lock (both versions) on the box's left-edge piece; netBb11 recovered by merging; NET_SPLIT cut the plain box through its middle (inside nearest to table-leg still points).
Single-scene trials (recorder locked_pct): NET_SPLIT=2 (still = |r|<=STILL_PX, outliers in no group): boxes_s310 94.4, bedroom_s321 0, carpet_rolling 82.2, hall_s310 96.7.
NET_SPLIT=3 (cut along colour regions, votes): boxes 92.2, bedroom 0, carpet 82.2, hall_s310 79.4 - hall f115: merged blob with only 2 moving points (10 still) paired with the still part made at f113, continued it, and the target took it.
Unexplained: one capsule_s303 NET_SPLIT=1 single run gave 42.2, three reruns 63.3 (deterministic otherwise).

## netBb13 = netBb11 + NET_FOLLOWMOV=1 (2026-11-19)
_follow: the target measured moving (own > STILL_PX) -> blobs measured still are not its. tuning 83.4/76.7/167; held 76.4/63.9/285; rooms 89.2/76.4/316. Figure plain 94.3/78.3, tile 93.0/66.9.
pulsing_light_wood 84.9 -> 48.0 (samples/design_046/netBb13_pulsing_wood.png): merged cube+box blob rightly left out, then the near search took a 37 px blob of unknown speed.

## netBb14 = netBb11 + NET_FOLLOWMOV=2 (2026-11-19)  ** best net tracker so far **
+ near search takes only blobs measured moving while the target moves (unknown speed is no evidence).
tuning 87.0/79.2/158 (netBb8 85.0/77.2/233); held 76.8/63.9/291 (72.6/59.6/415); rooms 89.2/76.4/316 (86.7/72.2/410). Figure plain 94.3/78.3, tile 93.0/66.9.
Flags: LITE=1 LITE_NET=Bb NET_MID=1 NET_REFINE=2 NET_CONNECTED=1 NET_SPAN=1 NET_PATCH=1 NET_ALIKE=1 NET_FOLLOWMOV=2
Open: capsule_carpet_s303 48.0 (netBb8 63.7), bedroom first lock on the box's edge piece, walker_on_tile s303 19.6.
## 2026-11-19 netBb15 (netBb14 + NET_NOJUMP=1 + NET_ACQMOV=1), compare3 part/off: seq 85.9/121 (netBb14 87.6/80), held 76.5/117 (81.9/196), rooms 91.8/44 (91.5/81); figure_plain 83.4 (94.3). Not adopted: the drop on a sudden 'still' fired on true instant stops (stop_and_go_wood_s304 f46) and on one-frame still measures of movers (carpet_rolling f7). NET_NOJUMP=2 (relock only, never drop) = netBb14 on 7 trial scenes: the relock never found a blob (triggers fall on frames without the net). Images samples/design_048/b15_*.png.
## 2026-11-19 capsule_carpet_s303 f103 wrong switch: not a camera step beyond LK (6 px that frame). Background points were kept whenever LK succeeded; 55 of 105 had been dragged along by the capsule's shadow and outvoted the world: fitted camera step ~9 px off the (right) sensors', a still white box 'moving' 8.8 px/frame. NET_BGIN=1: keep only RANSAC inliers as background points, one per 12 px. capsule s303 alone: fit = sensors' (13.2 vs 13.7 px), lock 81.1 (was ~47). Batch netBb16 = netBb14 + NET_BGIN=1. Image samples/design_048/switch_capsule_s303_f103.png.
## 2026-11-19 disk (user: delete what is not used): deleted data/netBb15_*, netBb4b_*, netBb8_*, netBb4_seq, acqdbg*, refchk_*, ccchk_*, spanchk_held, vetochk_held, ecoroi*_real, ecoret8_real, idle_t*_real, fig_* except fig_base and fig_netfmov2 (= netBb14), and the session's scratch runs: 7.4 -> 46 GB free. Scores above stay valid.
## 2026-11-19 netBb16 = netBb14 + NET_BGIN=1, compare3 part/off: seq 88.0/87 (87.6/80), held 80.8/125 (81.9/196), rooms 86.7/78 (91.5/81); figure plain 94.3 tile 93.0 (same). Better: capsule s303 46.9->81.6, s304 45.8->83.8, wood_fast 82.4->100, carpet_rolling 91.1->98.2. Worse: walker_on_tile s303 44.7->8.9, s304 85.5->35.2, bedroom s310 54.7->13.4, s320 71.5->15.6, wood_circle 86.2->75.3, walker_on_wood 84.1->77.1. Causes: netBb14 had recovered from slides by switches made on mis-measured (wrong-camera) speeds. (a) wood_circle f129: lock slid onto a still thing (vel 0.5), ball at 3.9-4.8 px/frame passes "moving with the target" (|flow - vel| <= 3 + 0.4 speed): never a switch. (b) bedroom s310 f76: the lock without points takes a blob-centre jump as its motion (vel 13.4 px/frame), then coasts on it (no points, unchanged vel) - no rival is 2x faster. Not adopted yet. Images samples/design_049/b16_*.png.
## 2026-11-19 disk (user approved): deleted data/netBb16_*, fig_netbgin, spd_realA, fresh306bTF, fresh309TF, blend311TF, samples/design_037, samples/design_039 (~15.7 GB). Scores in this log stay valid.

## netBb17 = netBb14 + NET_BGIN=1 NET_SWMOV=1 NET_COAST=1 (2026-11-19) — ADOPTED
compare3 part-lock / off-object (netBb14 -> netBb17): seq 87.6/80 -> 89.2/62; held 81.9/196 -> 89.5/52; rooms 91.5/81 -> 93.2/27.
Figures (lock): plain 94.3 -> 94.3, tile 93.0 -> 93.0 (outline plain 78.3 -> 84.7, tile 66.9 -> 56.1).
Worse scenes: tile_approach_s301 88.6/0 -> 84.9/6 (f174-179 point slides onto the cube's own shadow, no switch event);
walker_on_wood_s300 84.1/22 -> 70.5/46 (f20-33 point under the box on its shadow; f116 switch to the box's shadow).
Both: the target's own shadow not flagged light by the net. Images samples/design_049/b17_tile_approach_s301.png,
b17_walker_on_wood_s300_all.png.

## Net Bc (2026-11-20) — NOT usable in the tracker (my error)
Trained with train_motion_net.py (no boundary heads) instead of train_boundary.py (Bb's script); 400 scenes (140 old + 260 hard
seeds 2000-2259), 25 epochs, 13.5 min/epoch, best epoch 20 (val moving AP 0.954). First start crashed (H/W swapped).
eval_motion_net (40 unseen runs) Bb -> Bc: AP seq 0.797->0.855, held 0.751->0.787, real 0.901->0.884;
light_share seq 0.025->0.026, held 0.027->0.020, real 0.015->0.023. Mixed; shadow not clearly better.

## Own-shadow probe, Bb vs Bc (2026-11-20; samples/design_050/shadow_*.png)
On the target's own light pixels (truth: clean vs no_target diff), calibrated p(light) mean / p(moving) mean:
walker_on_wood f117 Bb 0.18/0.52, Bc 0.07/0.33; f124 Bb 0.14/0.40, Bc 0.24/0.59 (light only on the shadow's rim, interior called moving).
f30 (small shadow) Bb 0.76, Bc 0.67 (fine). tile_approach f174 Bb 0.22/0.33, Bc 0.55/0.21 (Bc better).
Training data: own-light area >= 1.7% of image in 0.9% of old frames, 7.2% of hard frames; f117's shadow is ~1.7%.

## See-through test v1 (texture energy in log intensity, seethru.py) — FAILED on truth masks, not put in the tracker (2026-11-20)
Probe on truth shadow / target masks (st_probe.py): own shadows on wood called shadow only 2/7 testable (f117/f124 False:
the shadow's log-texture 3x the ring's - in a 3x darker region the noise and 8-bit quantisation swamp the faint wood
grain after the 5x5 blur); targets called shadow 4/9 (walker f124, tile f172, camo f140...): an energy match is not
evidence of the same pattern. tile_approach's own light is mostly the reflection (brighter), outside this test.

## NET_SEETHRU=1 (see-through v2, 2026-11-20): LK on a blob's interior (>8 px from its rim) back one frame; see-through
when still points are too many for 1% false matches (binomial, ALPHA) and points moving with the blob are not -> light.
Truth-mask probe: big shadow interiors 16-82% still points, targets 0% (7 targets). 11-scene trial, netBb17 -> +SEETHRU:
walker_on_wood_s300 70.5/46 -> 77.1/31 (f116 switch to the shadow gone; f112-124 still off: a thin shadow blob with no
interior took the lock on rematch at f115, the box's own blob missing), capsule_s303 81.6/6 -> 82.7/4, the other 9 the
same (camo 97.1/0, 96.0/0 unchanged). Image samples/design_050/seethru_walker_on_wood_s300.png.

## NET_SEETHRU + thin-shadow points rule (a moving blob with significantly many still own points -> see-through), 11-scene trial
netBb17 / SEETHRU v2 / + points rule: capsule_s303 81.6/6, 82.7/4, 84.9/0; capsule_s304 83.8/2, 83.8/2, 84.9/0;
tile_approach 84.9/6, 84.9/6, 88.6/0; walker_on_tile_s303 62.0/43, 62.0/43, 66.5/35; wood_circle 95.4/5, 95.4/5, 96.0/4;
walker_on_tile_s304 85.5/1, 85.5/1, 58.1/50 (WORSE: the box's own blob excluded - still points from merged background /
reflection - the lock coasted off it f98-113, f146-154); walker_on_wood 70.5/46, 77.1/31, 59.1/66 (WORSE: f96-110 on the
shadow's corner). camo, bedroom unchanged. Points rule not adoptable as is. Images samples/design_050/seethru2_*.png.

## NET_SEETHRU=2 (v2 interior + points rule only when the still points' centre lies inside the moving points' hull), 11 scenes
netBb17 -> SEETHRU=2: walker_on_wood 70.5/46 -> 88.0/12; tile_approach 84.9/6 -> 88.6/0; the other 9 equal to netBb17
(capsule 82.7/4 & 83.8/2, walker_on_tile 62.0/43 & 85.5/1, camo, bedroom, wood_circle unchanged). Nothing worse.
Then NET_MINAREA=50 added (user 2026-11-20: a lock needs >= 50 px; smaller blobs never start/take/replace a lock).
NET_SEETHRU=2 + NET_MINAREA=50, 11 scenes (vs SEETHRU=2): walker_on_tile_s303 62.0/43 -> 86.0/0 (!); walker_on_tile_s304
85.5/1 -> 81.6/8 (f43/49/67/112: the mask took the pole / background beside the box, point 6-8 px off); walker_on_wood
88.0/12 -> 63.6/58 (f96: a full-box mask of 14933 px replaced by a 59 px blob on the shadow's corner - the box's own blob
missing that net frame; stayed to f118). Others unchanged. Images samples/design_050/minarea_*.png.
+ NET_SHRINK=1 (rematch pieces < 1/4 of the carried outline: no outline this frame), 11 scenes vs MINAREA alone:
walker_on_wood 63.6/58 -> 83.0/24 (f20-33 fixed; new f130-153: the carried, never-updated outline drifted onto the floor
and then the still white cube); walker_on_tile_s303 86.0/0 -> 81.0/9 (f116-125 a 115 px lock left in the background);
walker_on_tile_s304 81.6/8 -> 80.4/10 (a bloated outline holding the pillar's base kept 5395 px unchanged f62-71: the
right, smaller box blob refused as a "shrink"). Flaw: SHRINK trusts the old outline even when it is wrong.
Images samples/design_050/shrink_*.png. Only SEETHRU=2 alone has no scene worse than netBb17.

## NET_SEETHRU=2 + NET_PTSWITH=1 (rematch/near: a blob with significantly many still points and <= half moving with the
target is not the target's; per point, not the median), 11 scenes vs SEETHRU=2 alone: capsule_s303 82.7/4 -> 84.9/0,
tile_approach 88.6/0 -> 86.1/4 (f174-177, same slide as netBb17's but shorter), the other 9 equal. vs netBb17 nothing worse.

## netBb18 = netBb17 + NET_SEETHRU=2 — ADOPTED (2026-11-20); netBb19 = netBb18 + NET_PTSWITH=1 (not adopted: no better, one more rule)
compare3 part/off: netBb17 seq 89.2/62, held 89.5/52, rooms 93.2/27 -> netBb18 91.2/24, 89.5/50, 93.4/21 -> netBb19 91.0/28, 89.7/46, 93.4/20.
Figures unchanged (plain 94.3, tile 93.0). Per scene netBb18 worse only pulsing_light_wood 83.8/2 -> 82.7/4 (f50-51 lock on the still
white box beside the yellow cube); netBb19 also boxes_s310 (2), room_wood_ball_s321 (6: still grey box / table leg beside the ball).
Better: walker_on_wood 70.5/46 -> 88.0/12, tile_approach 84.9/6 -> 88.6/0, capsule_s303, office_s310, room_wood_ball_s310/s320.
netBb19 room_wood_ball_s321 first failed (plaster.png decode error: both batches wrote/read the procedural texture at once), rerun alone.
Images samples/design_050/b18_*.png, b19_*.png.
Unlocked frames (netBb17): 7.1% of counted frames, almost all before the first lock (bedroom f40-56, capsule/plain/pulsing f28).
DIS optical flow E-core 1 thread median: 160x90 ultrafast 0.8 ms, fast 1.1; 320x180 ultrafast 1.2, fast 6.6; 640x360 7.9 / 20.4.

## NET_APPEAR=1 (design 051, appearance.py: RGB 512-bin target/surround histograms, rematch + near only), 15-scene trial on netBb18
E-core cost after optimising (box-local ring, every 2nd pixel, target test once a frame): update 1.1 ms + target test & 4 blobs 2.1 ms
per net frame (13k px target). Truth-mask probe: target never "unlike", shadow/floor mostly "unlike", camo unknown.
Tracker trial vs netBb18: wood_circle 95.4/5 -> 98.3/0; walker_on_tile_s303 62.0/43 -> 58.1/30, walker_on_tile_s304 85.5/1 -> 76.5/17,
walker_on_wood 88.0/12 -> 81.1/24; the other 11 unchanged (pulsing_light_wood's white-box lock NOT prevented).
Cause (walker_on_tile_s304 f97): the true walker blob (1187 px, moving with the target) judged "unlike" and refused - the model
learns from the lock's outline, which often holds background (extra 0.2-0.6); the walker's look changes as it walks. NOT adopted.
Image samples/design_050/appear_walker_on_tile_s304.png.

## design 053 NET_HOLD=1 (user 2026-11-20: hold the lock by the target's own point group, not by the net's blobs)
Corner points only (Shi-Tomasi); new points on probation (2 frames moving with the group); group not trusted when most lost
and the rest unlike the prediction; net blobs join only holding group points or with their points moving with the group; a
net frame without its blob is no miss. Shadow corners move with the target: points where the net's p(light) > 0.5 dropped.
walker_on_wood alone: 61.4/62 (without the light drop: 5 of 8 group points on the shadow's corner) -> 89.1/10 (netBb18 88.0/12).
15-scene trial v1: walker_on_tile_s303 62.0/43 -> 70.4/28, pulsing 82.7/4 -> 84.9/0, walker_on_wood 89.1/10; but camo_s303
97.1/0 -> 21.3/109, hall_s310 98.3/0 -> 45.3/61, wood_circle 95.4/5 -> 72.4/50, kitchen 96.8/0 -> 83.1/32 and 7 more worse.
Cause (hall f6): no spatial limit on joining blobs, and "moving with" a slow group (tolerance 3 + 0.4 v > v) also holds still
points: the still grey box took the lock. v2: blobs only near the carried outline (9 px), points counted only when told apart
from still (|r| > tolerance) - rerunning. Images samples/design_050/hold_*.png.
NET_HOLD v2 (blobs near the carried outline; points must be told apart from still), 15 scenes vs netBb18: camo/hall/kitchen/
bedroom back to equal; better walker_on_tile_s303 62.0/43 -> 70.4/28, pulsing 82.7/4 -> 84.9/0; worse walker_on_wood 88.0/12 ->
73.7/41, room_wood_ball_s321 97.8/1 -> 89.4/16, walker_on_tile_s304 85.5/1 -> 79.9/11 (7 coast hand-overs), capsule s303/s304
(-2.3/-3.4), wood_circle 95.4/5 -> 93.7/8. Cause class: points where the target's outline meets something behind it (the
box's corner against the still pole, walker_on_wood f110; the ball in front of the grey box, room_wood_ball f84) or its
shadow's corners move with the target - every motion test passes them; and frames without a measure hand the lock over
(NET_COAST) more often. NOT adopted; not patched further. Images samples/design_050/hold2_*.png.

## walker_on_tile_s303 (netBb18, 43 of all 95 off frames) cause (2026-11-20)
Three stretches (f42-49, f65-73, f111-118), one pattern: the lock (whole box, ~5000 px, f28-30 / f52-60) shrinks to a
45-49 px piece at the box's corner in one net frame when the box passes in front of a still thing (purple pole f32, green
pillar f62); the piece sits at the junction, and as the box moves on it stays with the still thing; the switch back
comes 8-9 frames later. Images samples/design_050/b18_walker_on_tile_s303_{lock,a,b,c}.png. (NET_MINAREA=50 had fixed
this scene, 62.0/43 -> 86.0/0, but broke walker_on_wood via a 59 px shadow piece.)
Confirmed (debug run + net output, samples/design_050/net_walker_on_tile_s303_f33.png): at f33 the net's only blob near the
target is 45 px; Bb's p(moving) on the box f29 0.60, f31 0.64, f33 0.13, f35 0.02 - the net loses the whole box while it moves
12 px/frame (own points) and the camera step is right (sensor vs fitted within ~1 px). The tracker took the only blob. => net miss.

## Net (Bb) failure statistics on the 40 unseen runs (debug/design_045/net_miss_stats.py, every 2nd frame, 3498 frames, 2026-11-20)
Target missed (< 10% of its pixels called moving): 3.9% of frames; 90 of the 137 misses in the two walker_on_tile runs (55% of their
frames); elsewhere rare (tile_approach 6, walker_on_wood 4). Misses rise with plain targets (gradient median 5-10: 7.9%) and
4000-10000 px targets (10.8%) - the walker box on tiles.
Still things right next to the target (15 px) called moving: > 10% of the target's area in 30% of frames, > 25% in 10.6%,
> 50% in 3.6%; worst office_grey_clutter (30-34% of frames > 25%), pulsing_light_wood, capsule_s303, wood_circle.

## walker_on_tile miss cause: COLOUR (2026-11-20; scratchpad miss_ablate*.py)
Bb on walker_on_tile_s303 (82 frames): missed 54.9%; same frames without the shadow 64.6%, without the reflection 50.0% (not light);
with R and B swapped (the red box blue, the grey tiles unchanged) 0.0% missed, cover 0.16 -> 0.94; gray 7.3%. walker_on_wood
(blue box) 4.5% -> 0.0% swapped. The red box's pixels are called FLOOR (64-99%), not still: the net uses colour as a floor cue
(training floors: wood planks are red-browns, tiles/carpet/plain random colours) instead of motion. Bc (more data) the same (47.6%).
Fix candidate: colour augmentation in training (random channel order / hue shift of both frames together) - motion is colour-blind.

## 2026-11-21 net Bd (Bb + colour augmentation, 400 scenes, 25 epochs) — net miss stats, 40 unseen runs (3501 frames)
- Training: COLOUR_AUG=1 train_boundary.py Bd 16 160 90 25; best epoch 23 (val outline AP 0.879, own acc 0.986, fill IoU 0.713; val set 1140-1149, not comparable with Bb's).
- Target missed (<10% covered): all 3.9% -> 3.5%; walker_on_tile 54.9% -> 16.5% (colour shortcut largely fixed: red box now moving);
  rest 1.4% -> 2.9% (worse): walker_on_wood_s300 4.5% -> 41.6% (plain blue box called still, its floor reflection called moving),
  bedroom_carpet_walker_s320 7.2 -> 19.3, wood_fast_s300 0 -> 9.0, boxes_tile_cardboard_s320 1.1 -> 4.5.
- Still things near target called moving >25% of target area: 8.7% -> 5.5% of frames (hall_wood_window worse 15.7 -> 25.8).
- Mean target cover 0.879 -> 0.920. Figures: samples/design_050/bd_*.png (original | Bb | Bd classes).
- Tracker test (netBd18 = netBb18 flags with LITE_NET=Bd) running.
- Tracker netBd18 (netBb18 flags, LITE_NET=Bd, last.pt ep 24), compare3 part-lock / off-object vs netBb18:
  seq 91.2/24 -> 91.2/24; held 89.5/50 -> 92.0/29 (walker_on_tile_s303 off 43 -> 3); real 93.4/21 -> 93.5/57 (worse).
  Worse: hall_wood_window_s320 0 -> 24 (from f136 a still grey box beside the ball joins the lock; the point, at the mask's centre,
  falls between them), s310 0->4, s321 0->4; bedroom_carpet_walker_s310 0 -> 21 (first lock on a sliver of the box at the picture's
  left edge, f5-25 the point stays on the wall/table, switch at f26); walker_on_wood_s300 12 -> 20; rival_on_wood_s304 0 -> 11;
  capsule_carpet 6 -> 15. Total off 95 -> 110. NOT adopted (real group worse). Figures: samples/design_050/bd18_*.png. Figure scenes not run.

## 2026-11-21 net Bf: residual flow as input (user approved) — training
- Why: Bb/Bd decide plain interiors by appearance (Bb: colour shortcut; Bd: blue box on wood called still, its reflection moving;
  still box beside the ball merged); errors persist over stretches (Bb: 2 of 137 misses had the previous net frame right).
- motion_net.residual_flow: DIS ultrafast at 160x90 from the camera-carried frame before to this frame, /8 px, clip +-4, 0 where
  not valid; 2 more input channels (in_ch 9; meta flow=True; Runner adds it). Training computes it on the noisy augmented pictures.
  Cost: +0.5% GMAC (0.800 -> 0.804); DIS 0.23 ms P-core, 0.8 ms E-core -> robot ~2-2.5 ms per net frame.
- Warm start from Bb last.pt (new channels zero weight: outputs identical to Bb at start, checked); FLOW_IN=1 INIT=Bb MAX_LR=1e-3,
  8 epochs, 400 scenes, no colour aug. Backups *.bak_preflow.py in debug/design_042/jobs/.
- Light head kept for the tracker (light > 0.5 never chosen; see-through stays); new stat: target's own light taken as a mover.
- Bf result (8 epochs from Bb, last ep 7: val AP 0.771, own 0.981, fill 0.635). Stem weight norm per input channel: RGB 3.4-4.5,
  carried RGB 1.5-2.3, valid 1.6, flow 0.17/0.15 -> the flow is hardly used (warm start: old features already fit).
  Net miss stats Bb -> Bf (40 unseen, 3501 frames): miss 3.9% -> 8.7%; walker_on_tile 54.9 -> 59.1 (colour shortcut not fixed);
  rest 1.4 -> 6.2 (bedroom_carpet_walker 7-16 -> 39-55, camo_wood 2-3 -> 18-21, walker_on_wood 4.5 -> 29.2);
  merge>25% 8.7 -> 7.3; own light taken as mover (>25% of it): 5.1% -> 3.1% of frames (Bd 1.1%). NOT used; tracker not run.
- Confound: Bd and Bf both trained on 400 scenes (140 old + 260 hard, own shadows 8x more common) vs Bb's 140; both miss more on
  bedroom_carpet_walker / walker_on_wood and take less light for movers -> part of Bd's change may be the data, not the colour aug.

## 2026-11-21 net Bg: controlled test of the flow input (user approved) — Bb's recipe exactly + flow
- SEEDS_BELOW=2000 FLOW_IN=1 train_boundary.py Bg 16 160 90 15: the same 140 old scenes, 15 epochs, max lr 2e-3, from scratch,
  no colour aug; the only difference from Bb: the 2 residual-flow input channels. Compare with Bb: net miss stats (nms4) + light.
- Bg result (15 ep, last ep 14: val AP 0.614 vs Bb 0.623; stem flow weight norm 0.62/0.70 vs RGB 3.1-4.7: flow used, more than Bf).
  Net miss stats Bb -> Bg: miss 3.9 -> 2.3% (walker_on_tile 54.9 -> 32.9, rest 1.4 -> 0.8); merge>25% 8.7 -> 15.3% (worse in 25 of 40
  runs; capsule_carpet 21 -> 43, stop_and_go 15 -> 37, wood_circle 19 -> 40); own light taken as mover 5.1 -> 4.1% of frames.
  Cause of merges: DIS at 160x90 (8 px patches) smears the mover's flow onto the still thing it passes in front of
  (samples/design_050/Bb_Bg_capsule_carpet_s303_f90.png, Bb_Bg_stop_and_go_s300_f88.png).
  Tracker netBg18 (netBb18 flags, LITE_NET=Bg) compare3 part-lock/off vs netBb18: seq 91.2/24 -> 86.4/122; held 89.5/50 -> 87.9/101;
  real 93.4/21 -> 91.9/81. Total off 95 -> 304. tile_fast_s301 off 2 -> 41 (f139 ball passes in front of the green pillar, the lock
  goes onto the pillar's base and stays: samples/design_050/bg18_tile_fast_s301.png); walker_on_wood 12 -> 49 (bg18_walker_on_wood_s300.png).
  NOT adopted: dense flow as input trades misses for merges and the merges drag the lock. netBb18 stays best.

## 2026-11-22 netBb18nr = netBb18 without NET_REFINE=2 (target outline off; NET_SPAN then inert) — NOT adopted
Why tested: the outline is ~3/4 of the Rust target stage (refine_target 6.2-6.4 ms per net frame, E-core, room_wood_ball_s310, 156 calls/180 frames; ~20% of the 2-frame time), and compare3 (part-lock) never ablated it.
compare3 part/off: seq 91.2/24 -> 91.6/21; held 89.5/50 -> 86.7/82; real 93.4/21 -> 93.0/33; total off 95 -> 136. Outline score falls everywhere (seq 82.6 -> 45.8).
Worse: walker_on_tile_s304 85.5/1 -> 59.2/20 (net blob only a sliver of the plain red box: the lock sits on its edge, slides off when the camera turns, f134-151); walker_on_tile_s303 off 43 -> 53;
tile_approach off 0 -> 6; wood_fast off 1 -> 9 (f146-153 the point on the yellow cube's shadow / floor); rival_s303 0 -> 4; room_wood_ball s310/s321, hall_wood_window s320/s321, office s310/s321 2-4 more each
(room_wood_ball f88: the mask takes the table leg / grey box region beside the ball, the point between them). Better: walker_on_wood off 12 -> 0, boxes_tile outline 82-90 -> 96-98.
Conclusion: the outline keeps plain faces in the target (the lock's point stays on the object); keep it, make it faster instead. Images samples/design_052/nr_*_{netBb18nr,netBb18}.png.

# T76 step 1: exact classification of T75's new wrong regions vs T72 (cls76.py, res/cls_T75.json, samples draw/classes_T75/<a|b|c|d>/)

Method: per new false2 / spill2 frame (146 frames), each new wrong blob of T75 (lk51 leak blob, >= 30 half px, < 50 % covered by T72) is classified
with the simulator's own truth layers. Evalset clips (seq / held / real) have clean, no_target, no_shadow and no_reflection renders:
own light = |clean - no_target| > 2.5 outside the target geom; own shadow = own light made darker; own reflection = own light that also changes
without reflections. no_shadow re-shades the WHOLE floor, so it cannot isolate shadows (first pass mislabelled wood_circle because of this).
Photo clips (pho / phg) have the datagen own-light bit (shadows + reflections of the movers); split by luminance against the floor around it.
Class: (a) >= 30 % on own shadow, (b) >= 30 % on own reflection, (c) touches the mover's near zone otherwise (spill on floor / static object),
(d) otherwise (false). Frame class = worst blob class.

| class | frames | blobs |
|---|---|---|
| (a) own shadow | 58 | 89 |
| (b) own reflection | 4 | 4 |
| (c) spill on floor / static object | 41 | 44 (13 on static-object reflections, 2 on static shadows, 29 plain floor / object) |
| (d) false, unrelated to the mover | 43 | 43 (all wood_circle, plain floor) |

(Frame counts: a 58, b 4, c 41, d 43 = 146.)

- vs59seq_wood_circle_s300 (46 frames): NOT mainly the ball's reflection. Only g17, g110, g124 lie on the floating ball's own reflection (63 %, 32 %,
  43 % overlap; draw/verify/wood_circle_s300_g17_layers.jpg shows all truth layers). g107-109 are plain floor under the white cube's column, below
  its reflection (no reflection there in any layer). g125-164 are a HELD proposal region that slid off the ball's reflection onto plain floor
  (draw/classes_T75/d/vs59seq_wood_circle_s300_136.jpg). It is not the white cube's reflection either: no_reflection changes 0 px there.
  So 3 frames are (b) and 43 are (d). The T75 note ("the ball's reflection far below it") holds only for the proposal's first frames; the hold then
  carried it onto the floor.
- vs59phg_s9100 (40 frames): all (a). The T75 region covers part of the ball (its lower half) plus the ball's own shadow band on the floor
  (blob 100 % own-shadow px; draw/classes_T75/a/vs59phg_s9100_69.jpg). The shadow is carried by held proposal 160001 (= hold of proposal 60001).
- hall_wood_window s310/s320/s321: 15 frames (a), 1 frame (b), 4 frames (c), on static reflections.
- (c) else: pho s9000-9003 15 frames (floor band at the contact edge, partly over the shadow), cardboard s320 6, camo s303/s304 6, pulsing 4,
  room_wood_ball 5 (static reflections), bedroom s321 1, office s320 0.

## Lost hits (40): one mechanism
All 40 are frames where a T72 hold or a re-acquired chain was ended early by 'reanchor': a T75 proposal region covered the held mask, and the
proposal's own track / hold then ended or held off the mover.
- pulsing s304 77-99 (23): re-acquired chain (id 300000) 119 frames -> 1 frame, reanchored by proposal 60000/60001 (short track).
- bedroom s321 86-98 (13): re-acquired chain 28 -> 9 frames, reanchored by proposal 60001 that ends at g85.
- camo s303 79-81 (3): backward hold of object 1, 32 -> 9 frames, reanchored by proposals 60000/60001.
- pulsing s303 99 (1): hold of object 0, 139 -> 17 frames, reanchored by proposal 60002.
Fix in T76: hold76 flag PRA=0 (a proposal object never re-anchors the hold of a non-proposal object).

## Adoption weighing for T75 (cost rule: (a)/(b) < miss < (c), (d))
T75 vs T72 adds 62 frames of (a)/(b) (lowest cost), 41 frames of (c) and 43 frames of (d) (both cost more than a miss), against +164 / -40 hits.
(d) 43 frames are a single clip (wood_circle) produced by one held proposal that drifted off a reflection.

## hold72 and size change (for the record; user first said growth is not motion, then reverted)
hold72 counts size change as motion at: moving() line 225 (carried scale change |log s| >= MGS 0.15 -> moving), scale_motion() (T67 WS test,
inactive in T72 since DH=0), and the MOVE=0 still test's area term (inactive, MOVE=1). hold76 has flag GRM (default 1 = T72); after the revert
T76 runs GRM=1 (T72 hold behaviour unchanged).

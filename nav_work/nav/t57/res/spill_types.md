# T57: types of the T53n SPILL frames (tune 5, seen233 32, clean54 29) - 2026-12-23

Inputs: res/sets/wrong_{tune,seen233,clean54}_T53n.txt, chunk masks t53d/out/sets/SET/T53n, truth t53/seg/*.seg44.npz (half res 320x180),
true depth rendered with t54/rend54.py for the spill frames (f-3..f), drawings viewed for every event (representative + extra frames).
Measured per blob: size; median distance to the truth outline (dmed, half px; blobs start 4 px out because the scorer dilates the truth by 7x7);
distance to the image border; past = share of blob px the truth mover covered in f-8..f-1 (image coordinates); fut = same for f+1..f+8;
inverse depth of the blob vs. mover px nearby (1/m, larger = nearer); truth alignment = the shift (|dx|,|dy| <= 14) that puts the truth
outline on the strongest Lab image edges, and how much of the blob the shifted truth covers.
Note: "leading/trailing" is judged from fut/past because the image motion of the truth centroid is mostly camera motion.

## Types
- A  wrong side of an occlusion edge: a background zone right next to the mover across its outline, much farther away (mover 1.5-8x nearer).
  A-lead = the zone lies ahead of the mover (fut high, it gets covered in the next frames), A-border = the zone is a strip between the
  mover's outline and the image border. A-thin = a band <= 6 px wide along the outline at the box's floor contact (no depth break: the floor is nearer).
- B  newly uncovered background on the trailing side (the mover covered it 1-8 frames earlier, past ~1).
- C  strip at the image border that touches the mover but is not part of it (here a nearer surface entering the view).
- D  shadow / reflection / lighting: NONE found.
- T  (new) truth misaligned: the truth outline is offset by 3-14 half px from the box in the image; the "spill" is real box pixels
  (the shifted truth covers 76-100 % of the blob). Scoring artefact, not a detector error. All on fast movers (0.35-0.83 m/s) or fast turns.

## Events
| set | recording | frames | n | blob px | type | reason | representative drawing |
|---|---|---|---|---|---|---|---|
| tune | s217 | 159-162 | 4 | 68-79 | A-lead | small floor/curtain-foot patch just left of (ahead of) the box; 2.2 m vs box 0.8 m (inv 0.45 vs 1.25); fut 1.0 | t53d/draw/sets/tune_T53n/wrong/spill_s217_160.jpg |
| tune | s217 | 3949 | 1 | 171 | T | thin strip along the box's right edge; truth is off by (4,2) px, shifted truth covers 95 % of the blob | t53d/draw/sets/tune_T53n/wrong/spill_s217_3949.jpg |
| seen233 | s233 | 2561-2570 | 10 | 44-1942 (2 blobs/frame in 6) | A-lead | floor pocket between the box's lower-left edge, the rug edge and a floor shading line, ahead of the box (fut 0.6-1.0); 0.8-1.2 vs 1.8-2.8; 2569-2570 also a small piece at the left border | t53d/draw/sets/seen233_T53n/wrong/spill_s233_2564.jpg (first 2561, last 2570) |
| seen233 | s233 | 7191-7199 | 9 | 36-211 | A-lead | floor/table strip just ahead of the box's top-right corner (fut 0.9 -> 0), shrinking as the box covers it; inv 0.55 vs 0.75 | t53d/draw/sets/seen233_T53n/wrong/spill_s233_7193.jpg |
| seen233 | s233 | 7395-7403 | 9 | 68-238 | A-border | wall/floor strip between the box's top-left edge and the left image border (border dist 0-5), trailing side, never covered by the mover (past 0, fut 0); inv 0.48 vs 1.9. 7403 also a 77 px B blob (past 1.0) | t53d/draw/sets/seen233_T53n/wrong/spill_s233_7399.jpg |
| seen233 | s233 | 10351-10354 | 4 | 279-662 | A-border | white wall patch between the box's left edge and the left border; inv 0.37 vs 1.25; mover already stopped (speed 0.00, inside the 3 s hold); only the box's left face is detected | t53d/draw/sets/seen233_T53n/wrong/spill_s233_10353.jpg |
| clean54 | s270 | 5746-5756 | 11 | 1357-2193 | A-border | wall/door strip between the box top and the top-left image border (border dist 0 until 5754, then 15-29); 4 m vs box 0.55 m (inv 0.25 vs 1.8). In 6 of 11 frames the detection is ONLY this strip (box itself not detected) | t53d/draw/sets/clean54_T53n/wrong/spill_s270_5750.jpg (5746, 5755) |
| clean54 | s270 | 6859-6865 | 5 | 30-123 | A-thin | floor band 4-5 px wide under the box's bottom (contact) edge, at the left border; floor nearer than box (inv 0.92 vs 0.84), box moving down in the image (fut 1.0) | t53d/draw/sets/clean54_T53n/wrong/spill_s270_6860.jpg |
| clean54 | s271 | 532, 538 | 2 | 130, 75 | T | thin strip on the dark box's left side; truth off by -7 / -4 px, shifted truth covers 100 / 99 % | t53d/draw/sets/clean54_T53n/wrong/spill_s271_532.jpg |
| clean54 | s271 | 1560 | 1 | 75 | B (low conf.) | small patch right of the box at the right border, 40 % covered by the mover before; next frame is T, so it may also be truth offset | t53d/draw/sets/clean54_T53n/wrong/spill_s271_1560.jpg |
| clean54 | s271 | 1561 | 1 | 466 | T | detection sits on the real box; truth off by 14 px (speed 0.83), shifted truth covers 76 % | t53d/draw/sets/clean54_T53n/wrong/spill_s271_1561.jpg |
| clean54 | s271 | 2002 | 1 | 144 | T | truth off by 8 px, shifted truth covers 100 % | t53d/draw/sets/clean54_T53n/wrong/spill_s271_2002.jpg |
| clean54 | s271 | 2012 | 1 | 37 | B | thin strip at the box's right edge, past 1.0 (box was there), far wall (inv 0.37 vs 0.89) | t53d/draw/sets/clean54_T53n/wrong/spill_s271_2012.jpg |
| clean54 | s271 | 2124 | 1 | 788 | C | dark strip along the left image border, a NEARER surface entering the view (inv 1.08 vs box 0.93), touching the box region only at one end | t53d/draw/sets/clean54_T53n/wrong/spill_s271_2124.jpg |
| clean54 | s271 | 5459 | 1 | 106 | B | small patch above the box's top-right corner, past 1.0, trailing; inv 0.66 vs 3.0 | t53d/draw/sets/clean54_T53n/wrong/spill_s271_5459.jpg |
| clean54 | s271 | 8775-8776 | 2 | 31, 203 | B | detached floor patch left of the box, past 0.6 / 1.0 (box moved right) | t53d/draw/sets/clean54_T53n/wrong/spill_s271_8776.jpg |
| clean54 | s271 | 8785 | 1 | 128 | B | small floor patch left of the box, past 0.8 | t53d/draw/sets/clean54_T53n/wrong/spill_s271_8785.jpg |
| clean54 | s271 | 8826-8827 | 2 | 107; 44+182 | B (+T) | floor band under the box's bottom edge uncovered as the box shrinks in the image (past 1.0, same depth as the contact); 8827 also a 44 px T strip on the left edge (truth off -3 px) | t53d/draw/sets/clean54_T53n/wrong/spill_s271_8827.jpg |

## Frames per type (a frame with two blob types counted under the bigger blob)
| set | A-lead | A-border | A-thin | A total | B | C | D | T | total |
|---|---|---|---|---|---|---|---|---|---|
| tune | 4 | 0 | 0 | 4 | 0 | 0 | 0 | 1 | 5 |
| seen233 | 19 | 13 | 0 | 32 | 0 (one extra blob in 7403) | 0 | 0 | 0 | 32 |
| clean54 | 0 | 11 | 5 | 16 | 8 | 1 | 0 | 4 | 29 |
| all | 23 | 24 | 5 | 52 | 8 | 1 | 0 | 5 | 66 |

## If A + B were fully fixed
Spill frames left: tune 1 (T), seen233 0, clean54 5 (4 T + 1 C); vs T47 tune 13, seen233 3, clean54 13.
The T frames are truth offsets, so the real detector spill left would be tune 0 / seen 0 / clean54 1. (If A-thin is not fixed, clean54 10.)
Caveat: T47's spill counts were not re-typed here; T-type artefacts may be in them too.

## What each type needs
- A-lead (23): the zone ahead of the mover borders the mover's outline; its border with the box moves with the box (T-junctions slide),
  so its "own" edges look moving. Fix: an edge shared with the mover belongs to the NEARER side (occlusion ownership); judge the zone only on
  edges not shared with the mover, and those are static (floor/rug lines). Zones that are being covered (deletion side) shrink, they never grow.
- A-border (24): a strip between the mover and the image border: its only non-shared edges are the image border (no evidence) and static
  lines. Same ownership rule plus "image border = no edge" (unknown stays unknown, so the strip cannot be ADDED on unknown evidence).
  s270 5746-5756 is the worst case: the detector outputs the strip and NOT the box, so the fix must stop the strip from forming a seed
  (§99 found the strip passes the seed own-test; the box behind it is not seen as the moving neighbour).
- A-thin (5): outline a few px too wide at the contact edge; needs outline snapping to the colour edge, not zone logic.
- B (8): uncovered background on the trailing side kept for 1-3 frames (carry lag). Fix: when the carried outline is redrawn, px the mover
  just left (behind its trailing edge, static on their other edges) are dropped; small, mostly 30-200 px.
- C (1): near surface entering at the border; border-cut zone, same "border is no edge" rule as A-border.
- D: none - in this twin, lighting is not a spill source.
- T (5): fix the truth, not the detector: the seg44 truth for s271 (and s217 3949) is offset by 3-14 px during fast motion (timing offset
  off_ms?); the scorer could align truth to image edges (search +-14 px) before counting spill.

## Surprises
- No shadow/lighting spill at all; and only 8 B frames (all clean54 s271), so disocclusion is a minor source. A is 52 of 66.
- Most A is on the LEADING side (about to be covered) or at the image border, not trailing.
- 5 of 66 frames (4 of 29 on clean54) are truth misalignment: the detector is on the box, the truth is not.
- In s270 5746-5756 (11 frames, the biggest blobs) the box itself is missed in 6 frames; the output is the wall strip alone.
- s233 10351-10354 spill happens on a stopped mover (inside the 3 s hold).

# Iteration 015: pipeline as it stands (before the self-check work)

Status: written before changes. Code at the fovea evaluation.

## Each frame
1. Sensors: 1280x720 RGB; 640x360 copy; gyro; joints; ToF 8x8.
2. Camera motion: rotation from gyro, translation from joints, corrected by feature points when the
   background agrees; object's own points left out.
3. Background layer: last 8 kept frames warped as far (rotation) and as floor (plane), median.
4. Motion network on 4 aligned frames: map of "really moving".
5. Moving blobs from frame differences with tolerance; followed as candidates.
6a. No target: if one was just lost, look for it by appearance anywhere. Otherwise take the
    fastest confirmed candidate, preferring the top of a co-moving stack, only during a fixation.
    Cut it with GrabCut at full resolution, seeded by per-pixel motion evidence.
6b. Target held:
    - predict position from camera motion and velocity
    - colour model proposes regions near it
    - score each: colour, shape, size, distance; two memories, take the better
    - best >= 0.55 accepted
    - network map merged into the outline (NOT rescored: known fault)
    - NanoTrack second opinion; guides position on a miss
    - miss: wider search, same bar, relearn near a moving blob after 2 misses, lost after 12
7. Region hypotheses for the target only: object, shadow, reflection, residual. Clues: ToF on floor,
   lines run through, camera explains it, darker copy, stacked companion, network, floor contact,
   real size, appearance tracker, nothing moving. Evidence leaks 4% per frame. Object < 15% after 6
   frames: give up.
8. Still for 3 s: give up; a target that stops is no longer moving.
9. Head: steer at the target; fixations with hold on interest when searching; verify pause.

## Limits and their failure cases
| Limit | Fails when | Decision |
|---|---|---|
| Still for 3 s means give up | Object pauses longer, then moves | Accepted: defined by the user |
| Size score falls with area change | Half-hidden object emerges | Soft clue, accepted for now |
| Colour proposes the candidates | Same colour as neighbour merges them | Open fault, see next iteration |
| Floor is a plane at a known height | Rugs, sills, slopes, a swaying body, height error | NOT accepted: must become an estimate with a confidence |
| Object above its shadow | Light from below | Accepted, rare indoors |
| Only 15 Hz | Very fast object | Open, depends on the board |

## Known faults
- Final outline is not scored.
- No iteration when a result looks wrong.
- After a loss a far new target can be taken while the old one is still near.
- No occlusion state.

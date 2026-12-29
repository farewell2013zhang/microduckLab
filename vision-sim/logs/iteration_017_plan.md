# Iteration 017 plan: keep the target. NOT YET BUILT, awaiting the user.

Standard set by the user: more data is for training networks only, not for judging rules. A rule
must be 100% right or carry an explicit failure condition; only then can an improvement avoid
weakening what already works. Runs are reproducible, so changes are compared frame by frame.
So first: audit every clue against simulator truth (iteration 017a).

## New or changed steps, marked with *
Each frame:
1-5 as iteration_015.
6a. No target:
  * Target state LOST or HIDDEN first: head stays on the predicted direction, follows the motion
    model, searches outward from there. Candidates near it are preferred; a far new target needs
    more evidence, more so the sooner after the loss.
  * Only after the memory runs out: the normal search.
6b. Target held:
  * Generate outline proposals: colour region, colour + network, GrabCut near the target, NanoTrack
    box refined by colour.
  * Score every proposal in its FINAL form on the same clues plus: is it compact, does it fill its
    box, does the network agree, how much of it the background layer explains.
  * Take the best. All poor: keep the prediction, write nothing to memory, try next frame.
  * Memory written only from good frames.
7. Region hypotheses + state HIDDEN: target vanished next to something nearer (ToF, or a box it
  overlapped): keep predicting, expect it at the far side.
8-9 as before, head does not leave for a search while LOST or HIDDEN.

## Limits and failure cases
| Limit | Fails when | Decision |
|---|---|---|
| Area over x2 in a frame is suspect | Half-hidden object comes out; object very close | Lowers the score only, never a rule |
| Memory lasts about 3 s | Object hidden longer | Accepted: it is treated as gone |
| Prefers near candidates after a loss | A second object appears beside the lost one | Accepted, appearance still counts |
| Hidden means behind something nearer | Object drops out through a door | Accepted |
| Assumes smooth motion while hidden | Bounces behind cover | Accepted, search widens with time |

## Floor is an approximation (added at the user's request)
The simulator hands the code the exact camera height and a perfectly flat floor, so floor clues
score better here than they can on the robot. To do:
- estimate the floor locally from feature points on it, with a confidence, near the robot only
- lower the weight of floor clues as that confidence falls
- use the network's floor class where geometry is unsure
- held-out worlds with uneven ground, tilt and height error, to expose this

## Order of work after the audit
A. Replace hand weights with weights from the audit, per clue, as log likelihood ratios.
B. Keep the target (above).
C. Score every outline in final form.
D. Lines broken by the object as a way to find its edge: where the background layer predicts a
   line and the picture no longer has it, an object starts; lines that carry on are not an edge.
   Those points outline the object without using its colour. No help on a plain floor.

## D, refined by the user
Tell the floor's own lines from a region's outline first. Lines inside a region come from two
places: the floor, and the outline of the object or reflection. Only the first may be judged.
1. Floor lines: lines in the background layer, there before the region arrived, on the floor.
2. Leave out a band around the region's own outline.
3. Follow each floor line into the region:
   - carries on inside: floor still visible: reflection or shadow
   - ends at the edge: hidden: solid object, and the end points mark its edge
   - no floor line here: no opinion
The same test then does both jobs: is it a reflection, and where is the object's edge.

| Case | Problem | Decision |
|---|---|---|
| Plain floor | No lines | No opinion |
| Object marking parallel to a floor line | Reads as continuous | Recorded, rare |
| Fine or blurred floor lines | Not detected | No opinion |
| Strong reflection hides the lines | Reads as blocked | Recorded, to measure on shiny tile |

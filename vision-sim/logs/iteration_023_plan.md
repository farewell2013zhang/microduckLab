# Iteration 023 plan: the edge decides the outline

From the user: likeness is evidence, and edges are the most important clue to segmentation, even at
low contrast. Today the outline during tracking comes from colour and network; edges are only used
by GrabCut at lock.

Each frame, near the target:
1. Seeds. Inside: where the network is sure, or last outline shrunk. Outside: what the background
   layer explains. Neither is the answer, only where to start.
2. Edge map: gradient normalised by local contrast, so faint edges show.
3. Watershed from the seeds: they meet on the edge, and that is the outline.
4. Multi-frame motion decides the seeds where objects touch: what moves with the target inside,
   what the camera explains outside.
Template matching in a merged region gives a rough position only; it never supplies the shape.

| Case | Problem | Decision |
|---|---|---|
| Same colour as background, no shading | No edge | Accepted, motion only |
| Motion blur | Wide edges | Recorded, see on the robot |
| Strong pattern on the object | Inner edges cut it | Motion seeds |
| Dense background texture | False edges | Recorded, to test |

## Added by the user: an edge alone proves nothing
Inner patterns, floor lines and shadow edges are edges too. A candidate outline counts as an object
only if: it is closed (most of it lies on a real edge), and inside differs from outside in colour or
light. An edge with the same hue on both sides, only darker, is more likely shade than an object.
Watershed proposes; these clues judge; failing them falls back to the colour outline.

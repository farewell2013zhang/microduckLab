# Iteration 024 design: are two touching regions one object? NOT BUILT. Awaiting review.

Current code: edge_regions.py finds closed regions by edges, pairs them between consecutive frames,
scores the pair (colour, size, shape, texture), camera-compensated flow, share of outline newly
moved, network object prior, what is uncovered behind. Touching parts that move alike are merged.
tracker.py follows these regions, falling back to colour.
Problem: an object is cut by inner edges (highlight on a ball, box faces). A part wins a lock, memory
learns the part, and the rest is refused.

Proposal: for touching regions A and B, weigh together, accumulated over several frames:
| Evidence | For one object | Against |
|---|---|---|
| Motion over frames | Same displacement throughout | Differ, or one still |
| Relative position | Dividing line travels with them, unchanged | Line slides: one passes the other |
| Against background | Merged outer outline moves whole; background covered and uncovered outside | Part of the outer edge stays put |
| Appearance | Colour continuous across the line, same hue | Discontinuous; same colour is weak evidence only |
| Object prior | Network says one object | Network says part is floor |

Expected: ball halves merge; yellow cube against a yellow box stays apart; object and shadow stay
apart; walker's parts merge.
Cannot decide: just started moving (hold, no memory write); two objects moving together at one speed
(accepted); still object (network and appearance only).

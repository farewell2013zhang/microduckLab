# History up to 2026-11-01

Scores are percent of ALL frames unless noted. Before 2026-10-31 lock rates were measured only
after the first lock and read too high.

| Step | Change | Result | Why it failed or worked |
|---|---|---|---|
| 1 | Differencing + template patch | Boxes slid off the object | Tiny template held background; CCORR scores flat regions near 1 |
| 2 | Hard "must keep moving" rule | Reduced false locks, dropped real targets | One rule decided alone |
| 3 | Whole object: GrabCut + colour + shape | No giant boxes; rolling and low contrast fell | Strict match lost targets |
| 4 | Background layer as detector | Total failure, static scene locked | 17-30 false blobs a frame, alignment residual |
| 5 | Background continuity as veto | Best so far, floor lines | Veto also killed real balls |
| 6 | Motion-seeded GrabCut | Clean outlines | Unseen pixels counted as moving until fixed |
| 7 | Soft clues (colour, shape, size, near) | No better on old scenes | No lighting or deforming scene to show the gain |
| 8 | Region hypotheses | circle, approach, rolling near 95 | Clues shift belief; no single veto |
| 9 | Held-out worlds | Mean lock 67.7, min 12 | Exposed reflections, walkers, plain floors |
| 10 | Motion network clue (union) | Mean lock 75.1, outlined 69.6, min 32.8 | Best general version so far |
| 11 | Per-frame motion outline | Worse, off | Residuals joined the outline and polluted memory |
| 12 | Trust-weighted fusion | Easy up, hard down, off | walker 0% |
| 13 | Grey appearance search | Low contrast 22->80, others worse, off | Matches floor and boxes; no "is something moving here" |
| 14 | Full resolution for GrabCut | Under evaluation | |

Known structural faults found by the user, not by the numbers: box drawn instead of outline; lock
rate ignoring the search phase; final outline never scored because the network merged after scoring.

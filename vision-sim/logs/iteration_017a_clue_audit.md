# Iteration 017a: clue audit

Held-out worlds, seeds 300-301, 3213 tracked frames (tracked frames only, so already filtered and
leaning towards object; 93% are the object). "Object %" is how often the region really was one.

| Clue | Frames | Object % | Failure condition found |
|---|---|---|---|
| ToF above the floor | 2206 | 99.5 | Reading from an object beside the region |
| Network says real | 2697 | 98.8 | Region next to a real object |
| Companion below moves with it | 1621 | 98.3 | |
| Contact range disagrees with ToF | 2042 | 97.5 | |
| Real size steady | 2580 | 97.4 | |
| NanoTrack agrees | 2995 | 96.5 | |
| Nothing moves here | 56 | 100 | Few frames; says nothing against an object |
| NanoTrack disagrees | 161 | 30.4 | Strongest warning of all |
| Network says not real | 408 | 56.6 | Walkers, boxes, stop_and_go_wood; network sees part of them |
| ToF on the floor | 475 | 61.5 | Anything resting on the floor (carpet 265) |
| Darker copy | 152 | 65.1 | Dark or floor-coloured objects |
| Companion above | 117 | 66.7 | Two objects, clutter |
| Real size unsteady | 464 | 73.9 | Bad outlines, not the object |
| Contact matches ToF | 639 | 77.5 | True for anything on the floor |
| Lines run through | 90 | 80.0 | Was 346 frames, 87.9 before the rewrite; objects with little texture |

Conclusion: clues saying "object" are reliable. Most saying "not object" are wrong more often than
right, yet carried the largest weights. Hand weights were not justified.

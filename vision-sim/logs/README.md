# Iteration log

Every change to the tracker gets one file here: `iteration_NNN.md`.

Each iteration records:
1. Complete pipeline as it stands, written BEFORE the code changes, shown to the user first.
2. What is changing and why.
3. Results, run on what, how long it took.
4. Analysis of the worst frames, looked at, not only the summary.
5. Failure causes and proposed changes, with the complete new pipeline.

Rules:
- A limit that does not generalize is written down with its failure case, and a note on whether
  that case is accepted. Example: "outline area may change at most x2 between frames" fails when
  an object is half hidden and comes out. Over x2 is almost always wrong, but the case is judged
  on its merits, not by the number.
- Rare cases deliberately ignored are listed under "Accepted, even if real".
- Held-out worlds are never used to tune. Seeds seen once are no longer clean.
- Every number says what it is measured on.
- More data is for network training only, not for judging rules.
- Every rule is 100% right or lists its failure conditions, measured, not assumed.
- Compare versions frame by frame on the same runs, and explain what changed.
- After any code change, run one short real run before starting a long evaluation.

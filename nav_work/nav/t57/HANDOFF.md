# t57: T57 reduce T53n SPILL without adding any false (design 055 §103). HANDOFF 2026-12-24 -- FINISHED, NOT ADOPTED (T47 stays baseline)
Rules kept: offline, CPU, no NN/GPU/robot, <= 2 heavy workers, t53c/t53d/t53/t54rec untouched (code copied; t53d chunks only read), no truth files
written, no commits. Python ~/MicroduckLab/.venvs/vision-sim/bin/python.
## Files
tt57.py (truth timing re-render check), con53.py / seg53.py / eval53.py (t53c copies + T57 flags, off = T53n), evalrun57.py VAR (T53n | V1 | V1w | V2 | V3 |
combos with '+'; asserts the T53n config), prb57.py (probe scoring vs T53n), miss57.py (newly missed segments, drawn), cmp57.py (table), post53 / postset /
drawset / cmpset (t53d copies, t57 paths), qprobe.sh, qfull.sh, qresume.sh.
Results: res/t57.md (all steps), res/spill_types.md (input), res/probe_round1.md, res/probe_round2_V1w_V2.md, res/cmp57.md, res/sets/eval53_*, wrong_*, missed_*.
Drawings: draw/sets/{tune,seen233,clean54,clean54n,clean54s,clean54p}_{V1w,V1w+V2}/wrong/ and .../missed/; videos draw/sets/*/v*.mp4 (64, decode-checked).
## Timeline (expected written before each queue)
Step 1 tt57: ~15 min. Bit-identity check T53n chunk s217 126-210: identical.
Queue 1 qprobe (6 variants): expected 3.0-3.5 h, actual 16:08 -> 19:14 (3.1 h). Queue 1b (V1w+V2): expected 35 min, actual 37 min.
Queue 2 qfull "V1w V1w+V2": expected 12-13 h, actual 20:00 -> 08:18 FAIL at the last clean54 V1w+V2 chunk (KeyError 'ii': con53.maps early return with
0 tested px; fixed by adding the key, only V1 code reads it) -> qresume.sh 08:20 -> 08:33 DONE.
## Verdict
Truth: no time offset; T spill = camera pose spline over 120 ms truth-read gaps. V3 adds false (curtain). V1w: spill tune 5 -> 1, seen 32 -> 10, clean54 29 -> 25,
0 false, same segments on tune/seen (1 lost on clean54). V1w+V2: clean54 20 but 9 segments lost. Neither meets spill <= T47 (seen 3, clean54 13).
## Deleted 2026-12-24
out/ (probe + bit + full chunk pkls of the non-adopted candidates, 84 MB; rebuild: qprobe.sh / qfull.sh), dev/ temp flow caches, __pycache__.
No jobs or waiters of this agent are running.

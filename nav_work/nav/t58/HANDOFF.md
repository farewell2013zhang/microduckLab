# t58: T58 spill reduction on V1w (design 055 §104). HANDOFF 2026-12-25 -- FINISHED, V1w+W1+W2b ADOPTED (replaces T47 as offline reference)
Rules kept: offline, CPU, <= 2 heavy workers, t53/seg, t54rec/seg, t53d, t57 only read, no commits. Python ~/MicroduckLab/.venvs/vision-sim/bin/python.
## Files
fill58.py (gap-fill pose from 'cs' h states), seg58.py (-> seg_fix/TAG.seg44.npz, fixed truth), ana58.py (outline-edge check), truth58.py
(scorer truth switch TRUTH=fix|old), minor58.py (major/minor spill), con53.py / seg53.py (t57 copies + flags W1 [PS3], W2=1/2 [CP]; all off = V1w),
evalrun58.py VAR (tokens V1w, W1, W2, W2b, W1DBG), prb58.py, devscore58.py, idcheck58.py, postset / post53 / drawset / miss58 / cmp58 / cmpset, qA.sh, qB.sh.
Results: res/t58.md (all steps), res/cmp58.md (full tables fixed + old truth), res/probe_probe.md (+ _old), res/minor_def.md, res/truthfix_check.txt,
res/idcheck.txt, res/sets/eval53_*, wrong_*, missed_*. Drawings: draw/sets/SET_DET/wrong|missed, videos draw/sets/*/v*.mp4 (logs/video_check.txt).
Adopted detector outputs: out/sets/{tune,seen233,clean54}/V1w+W1+W2b. Run it: evalrun58.py V1w+W1+W2b K 2 SET TAGS.
## Timeline (expected written before each queue)
Truth fix: ~10 min actual. Dev runs (W1 x3, W2, W2b on 2 chunks): ~30 min.
qA probe: expected 3.8 h, actual 09:28 -> 12:57 (3.5 h); FAIL at the first rescoring (zsh mksplit 'set --' overwrote the det variable), fixed,
resumed 13:00: rescoring 3 min, V1w full 13:03 -> 18:45 (expected ~7.5 h, actual 5.7 h).
qB "V1w+W1 V1w+W1+W2b": expected ~16 h, actual 18:45 -> 06:33 (11.8 h). All DONE.
## Verdict
See res/t58.md step 5: V1w+W1+W2b false 0, major spill 1/3/7 vs T47 14/3/12 (fixed truth), s233 2280-2380 passes -> adopted. Caveats: total clean54
spill 17 > 13 (minor A-thin), 5 real segments lost vs V1w, clean54 is seen. V1w+W1 fails (clean54 major 15 > 12).
## Deleted 2026-12-25
Probe / dev / V1w / V1w+W1 chunk pkls (~100 MB; rebuild with qA.sh / qB.sh), T47/T53n symlinks, dev/ analysis scripts (h_an*, val_time, val_drop:
also deleted by mistake; their results are in res/t58.md step 1), olddraw scratch, __pycache__. No jobs or waiters of this agent running.

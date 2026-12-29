# T14 handoff (living note)
Round: "observe ~1 s before locking, then hold by appearance/outline" (design 055 §47).

## Code (Python, flags default off; flag-off = t13d c3 rows 0 diffs on t9b_l_s37 + t9f12_l_s42)
- t14/trust14.py = trust13d.Trust subclass + LW (long trust window) + HLD (slide guard) + FEAT=1 feature log.
  - LW=lw:NW:ZT[:OBS[:MEM[:EK]]]: trust decided at the NW-th net frame of a lock by Z = frac(epi>=TE) + whole-region epi share + straightness + travel (camera-compensated); EK=3 early drop as c3; OBS=1 reports 'observe' (not a lock) during the window.
  - HLD=h:AT:N[:WT[:B]]: trusted lock, per net frame s = [appearance LLR of whole object mask < AT] + 0.5 [whole-region epi share < WT]; sum over last N >= N -> drop 'slide', memory = last good mask (a >= AT, camera-carried) + table; B=1 bans the slid-onto part (as c3 ban).
- Offline: rp14.sh SUF "ENV" (trk_r14.py, score_h14.py), why14.py off ..., sum14.py BASE VAR... (all-wrong incl. invisible target, time-to-lock, LW/HLD events), anal14.py (per-lock window AUCs), anal14s.py (slide cue AUCs), draw14.py off|live ARM TOP [TAG].
- Online: bt14.sh "SEEDS" (arms t14c = c3, t14h = c3+HLD=h:0.0:2:0.1:1, TRUST_IMPL=py both), run_t14.sh, trk_live14.py, post_14.sh, *_14.py, clean14.sh (draws per run then deletes recorded frames: disk 12 GB at start).
- Movers t14/mover_l_s{87,88,89,90,91,92,93,95}.json (94, 96, 97 skipped: start in no-go margin). Seeds 87-95 used after this round.

## Offline results (12 tuning recs 37/39/42; logs/why_sw2.txt, logs/sum_sw2.txt)
c3 13.0% vw / kept 44.1, all-wrong 54.7%, ttl median 0.27 s.
LW (per-lock window) all worse: lw7 (0.5 s) 13.4/40.8, lw15 (1 s) 14.4/39.5; with observe output lw3o 12.4/34.9, lw7o 13.1/25.2, lw15o 15.2/15.6 (ttl 0.43/0.77/1.33 s). Cause: correct locks are short (186 of 344 trusted-correct locks end before 7 net frames) -> never trusted, no memory, no APP learning; window cues AUC 0.79-0.85 but wrong trusted locks give only 280 visible-wrong frames (most wrong locks happen while the target is invisible).
HLD: hA (0:2) 12.1/43.2, hB (-0.5:2) 12.2/44.1, hC (0.5:3) 11.5/42.4, hAb (+ban) 11.6/43.2, hAw (+w 0.1, ban) 11.1/43.0 (9/12 lower vw, slide 976->713), hBb = hB, hBw 12.1/43.9.
Slide cue AUCs (c3 trusted frames): appearance a 0.85 (onset 0.89); area ratio, step ratio, shift-IoU ~0.4-0.58 (useless).
Draws: t14/draw/wrong_types_off_c3/, wrong_types_off_hAw/.

## State
- Online batch bt14.sh "87 88 89 90 91 92 93 95" started ~23:50 2026-12-08 (logs/bt14.log, post.log, RUNS.txt); clean14.sh beside it.
- After: why_14.py live (done by post), boot_14.py, table_14.py -> decide; Rust port of HLD only if adopted.

## ROUND DONE 2026-12-09
- Online (table_online.txt, boot_online.txt): t14c vs t14h(c3+hAw) vis-wrong 37.5 -> 44.4 (+6.9, CI -0.3..+12.6, 2/8), kept 41.4 -> 36.4 (CI -14.4..+5.2), cov -2.1; types fresh 957->1259, slide 1107->920, relock 101->161, switch 23->44.
- Decision: LW and HLD not adopted, no Rust port. Design §47 and status T14 written. Draws draw/wrong_types_live_t14{c,h}/ (frames of runs deleted after drawing; scores/rows kept).

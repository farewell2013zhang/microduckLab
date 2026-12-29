# T19 handoff (2026-12-11): design 055 §52, realistic camera step, re-tune TE/trust, epi floor-reflection flag, truth v19, DEC/CONF re-check, T18 s112/s109 why
Nothing adopted into h2 (h2 = F1 + Be7f + A2 + c3 + stepfix). DEC/CONF untouched in h2 (user decision). Offline only: no variant passed the
offline-first rule (clear gain on most of 12 recordings without trading kept) -> no online runs.
## Files (nav_work/nav/t19)
- Step: fk_real19.py, realstep19.py (t15 copies) -> res/rs_TAG.npz for all 12 tuning recs (t9b = symlinks to t15/res). trk_r19.py = trk_r17 + REALSTEP=real|truth (off = 0 diffs vs t17 c3f).
- trk_r19b.py = trk_r19 + EPI_REFL=x (vpy_t19 set_epi_refl) + TRG=deg [TRGM=post|pre] turn gate (trust/ACQ/ban see no epi score when the camera
  turned > deg per frame in the last 2 frames). rp19b.sh SUF "ENV" = replay with vpy_t19, REALSTEP=real, cache_real, scored TRUTH=v19. sum19b.py BASE ARM...
- Rust: vision-rs vcore/src/epi.rs REFL_BITS/set_refl (default -1 = off: lower inverse-depth bound stays 0.7 x floor's), vpy set_epi_refl;
  build t19/target -> t19/vpy_t19/vpy.so; backups t19/bak. epi off = 0 diffs vs vpy_t13a and vpy_t15 (chk/epi0.py); tracker rows 0 diffs (20869 rows) vs vpy_t13a.
- Caches: cache_real, cache_truth (1.1 GB each). REFL caches deleted.
- Truth v19: truth/ (truth19.py, geom19.py near-plane clipping; score_h19.py TRUTH=v19, TRK_DIR=...; pool19.py; draw19.py; draw/).
- Twin logging note: res/twinlog_note.txt (camera.py Camera.render: copy data.cam_xpos/xmat under world.lock, append to CAM_STAMP_LOG line; trk_live19 LIVE_STEP=truth|real; ~half day; not done because offline did not pass).
- T18 why: t18why/WHY.md + draw/ (s112 fall, s109 blow-up).
- Results: res/phase1a.txt, res/table19.txt (all arms), res/dec19.txt, res/why19.txt, res/blobs19.txt.
## Key results (12 tuning recs, real step, TRUTH=v19)  vw / kept / AW-per-trk
c3r 13.1/40.8/53.1. te3 12.9/41.8/56.2; a3 (ACQ TE3) 12.8/41.1/55.1; t5a3 12.8/40.8/54.3 -> TE 4 stays.
REFL rf0 14.4/39.1/52.0, rf35 13.6/39.6/53.5 -> worse; blob-level s42 static strong 24.4 -> 25.1 (no effect).
TRG: trg3 12.5/37.9/42.8; trg4 12.3/38.9/43.3; trg5 11.4/39.5/46.5 (AW 10/12, kept 2/12); trg7 12.7/40.3/51.4; trg5p (trust only) 13.1/40.8/51.8; trg5a (ACQ/ban only) 11.4/39.3/46.3; trg5te3 11.3/40.0/48.3; trg5te2 11.5/40.2/54.6.
DEC: dc3 (c3r+DEC=d:20:2+CONF=k:2:1) 10.0/31.2/34.1 (kept 0/12); dtrg5 8.3/29.0/25.4 (kept 0/12).
## Next
1. TRG5 is the best trade so far (AW -6.4 for kept -1.4, ~4.6 AW pts per kept pt vs ~1.5 in T17) but kept still lower on 10/12 -> needs a kept-recovering part
   (e.g. ACQ chain evidence from still frames only for chain births, but hold existing correct locks through turns) before online.
2. Twin truth-pose logging (res/twinlog_note.txt) if online twin runs should match the real robot's step.
3. Nav: drop margin for Reached/TurnAway/Escape/in-place turns (T18 s112 fall); fix fall-time regex in t8/score_retreat_8.py.

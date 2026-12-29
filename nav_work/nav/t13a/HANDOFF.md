# T13a handoff (living note)

- Replay: t13a/trk_r13.py (net cache t13a/cache, 8-bit q_lo/light_lo/light + f16 scs; rows identical hit/miss, = T12 base on 600 frames), batch t13a/rp13.sh SUF "ENV", scorer score_h13.py, summary why13.py off SUF..., lockfeat13.py, still13.py, acq13.py, cf13.py.
- Module t13a/trust13.py: TRUST=ev:TE:NS:KMAX:BAN[:G], ACQ=gap:GAP:RP, SHOLD=mem:LIFE[:SMIN]. ACQ/SHOLD need vpy with set_force.
- Rust: vcore tracker.rs + vpy lib.rs got one-shot `force` (set_force(u,v,r)) used only when no blob passes steady acquire; backups t13a/src_backup/*.before_t13a. Not built yet -> build into nav_work/target_t13a, copy libvpy.dylib to t13a/vpy_t13a/vpy.so.
- Formal seeds chosen (start >= 0.3 m from zones_a): 63 64 67 68 70 71 (65 66 69 skipped).
- Live sidecar to make: copy t11/trk_live11.py -> t13a/trk_live13.py with Trust hooks (reset Trust on drop request), run scripts copied from t11 (run_t11.sh, batch_t11.sh), movers for 67-71 via t8/mover_t8.py.
## Offline results (12 tuning recordings, why13.py off base VAR; vis-wrong / kept / fresh)
- base 13.4 / 34.4 / 229 (= T12a). off13 (vpy_t13a flags off) 0 diffs on 2 full recordings.
- tr2 TRUST=ev:2:1:3:30 13.0/34.0/176; tr4 TRUST=ev:4:1:3:30 11.9/33.4/98 (11/12 lower vw)
- hold SHOLD=mem:150:0:1 (no trust) 15.3/39.7; holdS mem:150:0:3 14.2/36.1
- acq ACQ=gap:2:22 17.0/41.5/693; acqE gap:2:22:4:2 14.2/39.5/321
- combo TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:3 -> 12.6/40.6/194 (kept 12/12 up, vw 7/12 down)
- combo2 = combo with SHOLD ...:1 (running 10:13)
- combo2 13.2/45.0; c3 = TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 on vcore primitives -> 13.0/44.7/207 (kept 12/12 up, vw 8/12 down). table_off13.txt. CHOSEN for formal.
- Rust port DONE: vcore/src/trust.rs + vpy TrustRs, appear.rs bin_of pub + table_copy; build t13a/vpy_t13r (target_t13a). Py=Rust 0 diffs (t9f1_l_s39 10535 + t9f12_l_s42 10348 frames; APP_IMPL=rs both; pyrs13.sh, cmp13.py). E-core Rust trust per 2 frames p50 0.8 / p95 7.8 ms.
- Formal started ~10:58: batch_t13.sh seeds 63 64 67 68 70 71, arms t13b (h2) / t13x (+c3), log t13a/batch_formal.log, post_13.sh after each run, then table_13.py / boot_13.py.
- DONE 13:40: §46a + status T13a written; decision c3 adopted.

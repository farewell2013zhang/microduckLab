# T15 handoff (interim): image-based camera-step refinement
Files nav_work/nav/t15. PY=~/MicroduckLab/.venvs/vision-sim/bin/python.
## Step 0 (T13e replay, t13e/res/replay_table.txt): Be7f vs Et13e3, h2=F1+A2+c3, t9b 37/39/42 pooled
on 43.8 -> 42.2, vis-wrong 13.2 -> 10.0 %, kept (vis-weighted) 43.8 -> 42.2, to_wrong 17 -> 17. Rule (both not worse): kept worse -> h2 stays Be7f.
## Step 1 (src.py, headtime.py, offs.py, fk_truth.py [microduck_rl venv, MuJoCo FK of truth reads]; logs/src_s37.txt, src_s42.txt)
- Rendered picture vs exact truth FK at frames whose render time equals a body read: residual 0.55 px (net 90x160) ~= sim 0.46 -> render OK
  (best constant render offset ~-5 ms, small gain 1.03->0.89 px).
- Logged steps (tw = truth trunk + robotd head; rb = robot-side) equal truth at those frames (p50 0.001 deg) but have tail errors (p90 0.8-1.1 deg);
  on frames between body reads (~50 % of fast pairs) error p50 0.76-0.98 deg. rb rel. error 13-18 % of rotation (s37/s42), tw 10-15 %.
- Source: time sampling / alignment of robot-side state in the twin: body reads every 60 ms (10 % 120 ms), robotd ~30 Hz stamped in wall time while
  the sim advances in 20 ms bursts; pose at the frame interpolated -> errors ~ rate x misalignment (implied timing err p10 -15..-23 ms) and
  acceleration x gap^2. Not body sway missing, not head encoder, IMU integration adds ~20 % (rb vs tw).
- Real robot: 50 Hz encoders/IMU, continuous time -> sampling error 10-30x smaller; but unknown camera timestamp offset (GUESS 5 ms) and jitter,
  rolling shutter -> ~0.2-0.6 deg on fast head turns (112 deg/s p95). Same type, smaller; refinement still protects.
- Caveat: image residual of a floor homography has a parallax floor (~0.9 px fast); the rotation refinement absorbs part of the parallax.
## Step 2: stepfix.py refine() (floor-carried prev, phase correlation 90x160, rotation-only, 2 rounds, guards RMIN/MAXDEG/mad must not grow).
NOTE bug found: cv2.phaseCorrelate windows its 2nd input IN PLACE (pass a copy). Cost (bench_sf.py): P-core 1.5 ms, E-core 4.9 ms/frame
(1 residual 1.55 ms E-core) -> robot est. ~12-15 ms in Python; Rust/smaller FFT needed for "few ms".
## Step 3 (RUNNING at hand-back): run15.sh -> run15.out; trk_r15.py (= trk_r13e + STEPFIX / SF_LOG flags, default off), score_h15.py,
blobs15.py (false blobs/f from net cache), cmp15.py (table; run after RUN15 DONE: $PY cmp15.py > res/table15.txt), draw15.py NET TAG (drawings).
Order: Be7f base (t13e cache, read-only), Be7f sf, Et13e3 base, Et13e3 sf; ONE process.
## Step 3 DONE: res/table15.txt (cmp15.py base sf). Pooled vis-wrong Be7f 13.2->8.1, Et13e3 10.0->8.0 (fresh wrong 42->11 / 63->14,
false blobs/f -31 %), BUT kept 43.8->39.9 / 42.2->35.8 and net mover recall 0.336->0.299 -> fails 'both not worse' on logged steps.
## Step 1 CORRECTION (agent 2, 2026-12-09): the '13-18 % of turn' figure was mostly error of the TRUTH, not of the logged step:
fk_truth.py interpolates the 60-120 ms reads LINEARLY; picture residual (fast pairs) fk exact 0.5 px but between reads 2.0 px, while
rb is 0.7-0.95 px everywhere. Cubic spline (fk_real.py RS_INTERP=cubic) -> between reads 0.9-1.1 px (still > exact). Logged rb on
exact pairs: err med 0.002 deg, p90 1.3-1.7 deg = sparse tails (the real twin artifact). vs cubic truth rb fast rel 9-17 %.
## Step 2b realistic step: fk_real.py (FK at t - d, d = 5 ms + N(0,2 ms), cubic) -> realstep.py (M fit, encoder 0.088, play AR1 0.2 deg
1 s, gyro yaw bias 0.1 deg/s; no rolling shutter) -> res/rs_TAG.npz; trk_r15 REALSTEP=real|truth. real vs cubic truth: fast med 0.32 deg,
p90 0.63, rel 7 %; picture residual exact pairs better than rb (0.54-0.64 vs 0.71-0.83, p90 1.3-1.6 vs 2.5-3.6), between reads worse
(1.1-1.2 vs 0.7-1.0, inherits spline error). run15r.sh -> run15r.out (rs, rsf x Be7f/Et13e3); then $PY cmp15.py > res/table15all.txt.
## Results (res/table15all.txt, cmp15.py; pooled t9b 37/39/42, h2 = F1+A2+c3): on/kept % | vis-wrong % | false blobs/f | mover recall
Be7f base 43.8|13.2|1.36|.336  sf 39.9|8.1|0.94|.299  rs 42.1|12.8|1.28|.333  rsf 36.5|10.6|0.96|.297
     rsT (refined step only in tracker Hm) 42.8|12.2  rsm (SF_MAXDEG=0.6) 43.9|9.7|1.23|.323  rsx (SF_EXCL=1 net mask left out) 38.7|10.4
Et13e3 base 42.2|10.0|0.77|.286  sf 35.8|8.0  rs 39.2|8.1|0.74|.288  rsf 35.7|7.3
- realistic step barely changes Be7f (kept -1.7, vis-wrong -0.4): the twin step artifact does NOT depress the metrics much.
- Et13e3 under rs: kept 39.2 < Be7f 42.1 -> h2 stays Be7f.
- sf (MAXDEG 4) loses kept/recall: big movers filling the view pull the phase-correlation peak (draw/sf_Be7f_t9b_l_s42_f7382_lostmover.jpg);
  correction p90 ~1 deg > injected error p90 0.6. Cap SF_MAXDEG=0.6 (rsm) passes the rule under realistic steps (37/39 better, 42 kept -0.9).
- sfm (logged step + SF_MAXDEG=0.6): 44.8|12.8|1.32|.331 -> both not worse vs base 43.8|13.2 (per recording mixed: s37 kept -5.5, s42 +5.7).
- DECISION: adopt STEPFIX=1 SF_MAXDEG=0.6 (protects the real robot; clear gain only under realistic steps). Online twin eval SKIPPED:
  the twin runs on logged steps where the gain is marginal/noisy (+1.0 kept, -0.4 vis-wrong) -> not 'clearly better'.
## Next (agent 3): adopted -> STEPFIX SF_MAXDEG=0.6 (flag), Rust port (vcore stepfix, rustfft crate cached
offline, or own DFT at 90x160 / 45x80; 0 diffs when off; Py/Rust match on refine()), then paired online eval seeds 98-105 ONLY (106+ = T16).
Draw: draw/sf_Be7f_t9b_l_s42_f92_better.jpg, f7466/f6680_worse, f7382_lostmover (draw15.py NET TAG NB NW NLOST).
Twin logging fix proposal: log the truth pose (trunk qpos + 14 joints, or camera xpos/xmat) INSIDE the render callback at the exact sim
time of each rendered frame (same record as the frame id), and stamp robotd states with sim time instead of wall time; then the
online twin uses render-time poses (no 60-120 ms read interpolation, no wall/sim misalignment).
## Agent 3 (Rust port) DONE 2026-12-09, see design §48 items 7-9
- Sources: vision-rs/vcore/src/stepfix.rs (+lib.rs mod, Cargo.toml rustfft 6.4), vpy/src/lib.rs StepFixRs; backups t15/bak. Build: CARGO_TARGET_DIR=t15/target cargo build --release --offline -p vpy; cp libvpy.dylib t15/vpy_t15/vpy.so. Env: source t15/envc.sh.
- trk_r15 SF_IMPL=py (default)|rs|cmp (both, logs rot diff; prints SFCMP / SFT timing). draw15m.py (DRAW_B cache name, DRAW_PFX).
- 0-diff flags off: out/..rp_off.jsonl / rp_off2 (new vpy) vs t13d c3: 0 lines (scratchpad dif.py drops sf/T/tm/x).
- Py vs Rust: p99 0, max 0.049 deg (10596 fr), 21 fr > 1e-3 deg. Tracker: rp_sfrs vs rp_sfm_Be7f not 0 lines (1214; chaotic amplification), id/path/hits 0 diffs, scores same.
- Timing E-core 2.6 ms mean (p90 3.6), P 0.7. Algorithm unchanged -> no replay needed.
- Not done: paired online twin eval seeds 98-105 (user decision earlier: skipped as marginal); integrating StepFixRs into Rust pipe.rs/PipeRs (only exposed standalone).

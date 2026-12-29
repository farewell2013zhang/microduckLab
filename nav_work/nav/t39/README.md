# T39: smooth twin mover, re-recorded twin set, turn-aware acquisition (TURNDEF) — design 055 §75

## Part A: twin mover (repos/microduck_rl body_server.py, branch dev/local, uncommitted; backup t39/body_server_before.py)
- `MOVER_SMOOTH` (default 1; 0 = old instant-yaw staircase mover), `MOVER_YAW_RATE` deg/s (default 150, mover key `yaw_rate`).
- The box is a body following its path point ("carrot"): unicycle, forward only along its yaw, speed 10/s x distance (lag 0.12 m at
  1.2 m/s), <= 1.5 m/s, pure-pursuit bound (cannot circle a carrot beside it), no forward motion while the carrot is > 75 deg off the nose
  (turns in place), yaw steers towards the path point >= 0.15 m ahead (`_ahead`: turns before a leg starts).
- Leash legs (`_smooth_leg`): 8-connected Dijkstra route -> line-of-sight shortcut over walkable cells -> corners rounded (quadratic arcs,
  r <= 0.5 m, shrunk until walkable) -> speed <= v, <= 0.85 x yaw rate / curvature, accel <= 1.5 m/s^2 rest to rest, path direction never
  turns faster than 0.85 x yaw rate, first a turn on the spot from the current yaw.
- Give-way wait / detour / pass-through: unchanged logic on the carrot; the body follows it under the same limits (`_hold` while waiting).
- Logging: `MOVER_LOG=path` -> "sim_t x y yaw mode" every 20 ms; `movables()` also returns `mover_yaw`. Rows (follow.mover_w, Rust) unchanged.
- Truth: t19/truth/geom19.py uses the logged yaw when RUNS/TAG.mover.txt exists (position still from the rows, as truth_9; backup
  t39/geom19_before.py). Online truth (t34/truth21.py) uses geom19 too -> logged yaw for the new online runs.
- Check (headless, `mover_test39.py`, 240-400 s, seeds 37/39): old max yaw/frame 180 deg, 169-198 jumps > 30 deg; new max 9.8 deg/frame
  (150 deg/s), 0 jumps; crab (motion vs yaw) p95 4.5 deg; max speed 1.46 m/s. Body > 0.15 m off the walkable grid in 8-43 of 6154 frames,
  mostly pass-through after a failed detour (the carrot jumps there; old mover slid at 1.5 m/s through it too).
- Twin check (t9ntest_l_s39, 155 s): logged yaw max 10.0 deg/frame, 0 jumps > 30 deg (`yawchk39.py`).
- Clip: t39/vid/mover_old_vs_new_s39_t20-45.mp4 (H.264 avc1, left old snap, right new smooth, free camera following the box).
- vision-sim (datagen.py, gen_data.py, t33/t34 gen): movers never rotate (mocap quat fixed), they translate along polylines with instant
  direction changes (no yaw snap, no appearance jump). Not changed: no snap to fix, and the held-out sequences must stay fixed for comparability.

## Part B/C: see §75 and res/
- Queue: q39.sh (qA39 twin: 12 recordings + 24 online pairs t34s/t34t; qB39 offline: TURNDEF grid on old 12, select39.py, post39 per new
  recording, grid on new 12, sim t31 E/S + t34 long E/S). Tables: res/grid_old.md, res/grid_new.md, res/sim39_td4520.md, res/finl39.txt,
  res/select.txt, res/chkl39.txt (live replay gate). Eval: eval39.py (fair36 metrics on v38), sim39.py. Lost-frame images: draw/ (draw39.py).
- Test leftovers: t9ntest_l_s39 (155 s twin check run).

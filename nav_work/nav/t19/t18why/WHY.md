# T19 / t18why: why t18x fell on s112 and why s109 wrong locks went from 899 to 3700 (2026-12-11)
Data: t18/runs (logs, live/trk_live rows, truth.npz) and t18/frames_*_live_v.npz. Nothing was replayed or re-run.
Scripts (here): dumpA.py (nav rows in a time window), neardrop.py, segs.py / segB.py / catB.py / navseg.py (lock segments),
turns.py, strongturn.py, strongrate.py, annot.py (drawings).
**The camera frames of the t18 runs (runs/TAG_frames) are deleted**, so new original | result images could not be drawn.
annot.py reuses the t18 draw17 jpgs (original | result for frames a-6, a and a+10; green = truth mover, red = lock) and adds a
text strip with the lock id, trust tr=[net frames, strong frames, trusted], CONF state, path, camera yaw rate and nav act.

## A. Fall in t18x_l_s112
- **When:** sim_t 563.76, the last log row: "FALLEN at goal 3". Truth yaw jumps from 0.42 to 2.35 and head height from 0.12
  to 0.013. **runs/t18x_l_s112_ev_fall_t3.png is the wrong picture.** score_retreat_8.py takes the fall time with
  `FALLEN[^0-9]*([0-9.]+)`, which reads the "3" in "goal 3", so the png shows t = 3 s. Fix: use R[-1]['sim_t'].
- **Where:** at the stairwell edge. The robot stood within 0.3 m of the drop for 51 s (513-564 s) and then stepped in: the drop
  distance went 0.37 m (505 s), 0.24 (548), 0.16 (556), 0.07 (561) and 0.00 (563.4).
- **What it was doing in the 10 s before:** nav mode was `Reached` and the follow goal_w stayed fixed (the viewpoint had been reached).
  - The robot turned in place (vx = 0, vyaw ±0.8), changing direction about every second. Follow acts in 497-564 s: Stand 445,
    Turn(-1) 255, Turn(+1) 189, Walk 1.
  - From 557.4 s it was in TurnAway (ToF near 0.09-0.13 m; n_hit 20-64).
  - One `Escape` at 560.40 s (vx 0.30, vyaw 0.4) walked it from 0.16 m to 0.07 m from the drop. In-place turns then moved it the
    rest of the way: 0.24 → 0.16 m during 548-556 s, with no Walk act at all.
  - Head attitude was normal until the fall (now_h ≈ 0.12). The nav log has no head command field.
- **Tracker:** from 541 s to the fall there were short locks id142-149 (0.1-3 s each, mostly net@).
  - 5 of these 8 locks were `observe` for their whole life (CONF gate). They then went tr [1,0,0] → [2,0,0] → [3,0,0] and were
    dropped as untrusted by c3.
  - Over 497-564 s there were 463 lock rows (340 track, 123 observe). Their ground hint has a median of 0.63 m, so the locks sat
    right next to the robot.
  - Drawing f8396 (id137) shows the lock on the dark stairwell void itself, a memory relock that passed CONF. The mover was 1.5 m
    away and in view 31 % of the time.
  - Each lock or observe flip changes the follow act between Turn(+1), Turn(-1) and Stand. That is the back-and-forth turning
    that walked the feet over the edge.
- **t18c s112:** never closer than 1.20 m to a drop in the whole run, and the trajectories had diverged long before, so there is
  no like-for-like comparison. Across all 8 seeds, x's minimum drop distance is 0.00 / 0.12 / 0.12 / 0.18 / 0.27 m on 5 seeds;
  c's is ≥ 1.0 m on 7 of 8 seeds (s113: 0.13). x turns in place 47-67 % of the time against c's 21-47 % (turns.py).
- **Most likely cause:** two things together.
  - A nav and drop-safety gap: Reached, TurnAway, Escape and in-place turns keep no margin to a known drop. Escape pushed toward
    it, and turn drift does the rest.
  - The tracker set it up: false locks on the stairwell void and edge kept the follow goal there, and the CONF / c3 lock flicker
    produced the endless alternating turns.
  - It is not a policy or terrain glitch on open floor.

Drawings for A: draw/slide_t18x_l_s112_f8120_vw12_n14_annot.jpg (id133, t501) and draw/fresh_t18x_l_s112_f8396_vw13_n83_annot.jpg
(id137, t517, lock on the stairwell void).

## B. Seed 109: AW 899 (c) → 3700 (x)
- **Segments:** x has 154 lock ids against c's 64, and tracking (trk) is 40 % of frames against 12 %.
  - The 14 largest x segments hold 2294 AW frames, which is more than 80 % of the 2801 extra frames (segB.py):
    - id96 f6741-7248 (t418-449): 423 AW. Memory-region path, acquired by ACQ chain. 48 hold rows, and several path relocks inside
      the same id (tr restarts); drawings f7061 and f7163.
    - id137 f9070-9350: 269 AW.
    - id77 f5681-5910: 217 AW.
    - id112 f8058-8278: 215 AW.
    - id94 f6511-6710: 188 AW (memory relock trusted at once).
    - id145 f9852-10071: 174 AW (drawing f10010).
    - id154 f10314-10494: 173 AW (67 strong frames in 88).
    - id65 f4979-5142: 150 AW.
    - id101: 105 AW. id63: 99 AW (the only one of these where DEC fired). id141: 92 AW. id74: 74 AW. id43: 67 AW (net, hold).
      id126: 66 AW.
  - 13 of the 14 were acquired by chain or memory (tr0 [1,1,1,'chain'] or 'mem'), which makes them trusted at birth.
  - Trusted 96-100 % of their rows. CONF `observe` only 3-10 % of their rows. DEC fired in only 3 segments of the run (205 AW).
- **Where the locks sit:** in 3068 of the 3700 AW frames the mover is out of view, so these are background locks.
  - The visible cases are a floor patch beside the rug edge (f7061), a switch or slide onto the background (f10010, f4428), and
    trusted memory relocks (f5407, f8374).
  - The objects in the out-of-view segments cannot be seen, because the frames are deleted.
- **Why CONF and DEC did not stop them, and why x makes more of them:**
  - Both gates count strong epi frames, and static objects get strong frames when the camera rotates. This is the logged
    camera-step rotation error from T18 part B.
  - Strong share of wrong-lock net frames by camera yaw rate (strongrate.py):

    | Run | < 10 deg/s | > 10 deg/s |
    |---|---|---|
    | c s109 | 7 % | 0-27 % |
    | x s109 | 38 % | 60-66 % |
    | c s112 | 2 % | 31-37 % |
    | x s112 | 5 % | 23-31 % |

  - x's camera rotates faster than 10 deg/s for 72 % of the time on s109 (c: 60 %) and 74 % on s112 (c: 36 %).
  - x turns in place far more. On s109, turn direction flips 53 times per minute in x against 25 in c. During the x wrong
    segments the robot turned 120-750 deg in place (acts Turn 30-60 %); during the c segments it mostly stood (5-108 deg).
  - The loop that results:
    1. CONF observe or a dropped lock sends nav into search turns.
    2. The turns make static blobs strong.
    3. A chain or memory relock is trusted at birth, and CONF (2 strong frames) passes within 2-3 net frames.
    4. DEC (20 measurable net frames without a strong frame) never fires while turning goes on.
    5. Nav follows the lock and turns again.

Drawings for B (draw/): relock_t18x_l_s109_f7061_vw11_n96_annot.jpg, relock_t18x_l_s109_f7163_vw32_n86_annot.jpg,
slide_t18x_l_s109_f10010_vw33_n56_annot.jpg, slide_t18x_l_s109_f4428_vw34_n62_annot.jpg,
fresh_t18x_l_s109_f5407_vw6_n58_annot.jpg, fresh_t18x_l_s109_f8374_vw8_n12_annot.jpg.
Not drawable because the frames are deleted: the out-of-view background-lock segments (id137, id77, id112, id94, id154, id65 and others).

## Suggested fixes (not implemented)
1. **Nav (A):** keep a margin (for example 0.35 m) to known drops or no-floor for Reached viewpoints, TurnAway / Escape and
   in-place turns. Below that margin, back away from the drop first; Escape must not walk toward a drop. Add hysteresis to search
   turning: no direction flip faster than about every 2 s.
2. **Trust (B):** a strong frame taken while the camera yaw rate is above about 10-20 deg/s should count as "cannot tell". That
   means no CONF credit, no trust earning, and no reset of the DEC no-strong counter. Better still, evaluate with the realistic
   step (T18 next 1, REALSTEP).
   Chain or memory births should need one strong frame at a low rotation rate before CONF says track.
3. **Lock targets:** no lock on blobs inside drop or no-floor regions (stairwell void, f8396).
4. **Tooling:** fix the fall-time regex in t8/score_retreat_8.py. Keep or regenerate the camera frames for runs that will need
   wrong-frame drawings.

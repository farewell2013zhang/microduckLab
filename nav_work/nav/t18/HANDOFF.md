# T18 handoff (2026-12-09) — design 055 §51: trust decay + memory only from earned locks (A), why epi fires on static objects (B)
## A code (Python only, flag default off; off = trust17 = c3)
trust18.py DEC=d:N[:MS]: trusted lock with no strong frame in its last N measurable net frames -> untrusted again (c3 rules: earn 1 strong in 3 net frames or drop+ban), not remembered, CONF cleared; lock with < MS (2) strong frames in its life never becomes memory and does not erase older memory.
Toolchain = t17 copies (trk_r17/trk_live17 import trust18; rp17.sh, bt17.sh, run_t18.sh, m17.py, table_17.py); fin18.py = online paired summary + bootstrap.
## A offline (12 tuning recs, logs/m18_s1.txt)  vw / kept / AW-per-trk
c3 13.0/44.1/54.7; d5 12.8/39.0/48.8; d10 12.8/40.8/49.9; d20 12.8/42.0/50.4 (AW 11/12 lower, kept 1/12 higher); m2 (memory rule only) 12.7/42.4/50.9; d10+CONF 10.9/33.1/40.0; c3+CONF 10.8/35.0/41.0.
No variant better on both -> by the offline rule no online run; online run anyway for CONF (T17 "needs online") with d20+CONF=k:2:1.
## A online paired (8 seeds 106,108-114, t18c=c3, t18x=c3+DEC=d:20:2+CONF=k:2:1; logs/fin18_online.txt) x-c mean [95% boot CI]
AW/trk 85.8->63.2 -22.7 [-43.6,-6.1]; kept 36.9->27.1 -9.8 [-18.2,-1.3]; vw 31.2->24.1 -7.1 [-17,+3.6]; tracked 24->13%;
coverage 24.7->38.0 +12.9 [+3.8,+22.1] (s112 x missing: fell); target in view 5.3->8.0 +2.7 [+0.9,+4.4]; search 75->87%; falls 0 vs 1 (t18x_l_s112, runs/t18x_l_s112_ev_fall_t3.png, not analysed); s109 x much worse (AW 899->3700, draw/wrong_types_live_t18x/relock_t18x_l_s109_f7061_*).
Decision: NOT adopted automatically (kept clearly worse, 1 fall); it is a trade-off (fewer background locks, more search/coverage/in-view) -> user decision.
## B (partB/RESULTS.md, summary.md, draw/)
Hypothesis "floor-plane parallax on static objects" is WRONG: epi fits any depth nearer than the floor; static strong rate is flat in height and does not grow with |t|/Z.
Main cause = logged camera-step ROTATION error (twin artifact, T15): static blobs strong at TE 22.4% (logged) -> 9.8% (truth step) / 9.7% (robot-like sensor step); stepfix 0.6 deg only 21.8%. Also: reflective floor, depth edges, near objects under fast turns (linearisation), T7v truth misses the mover at close range (some 'static strong' are the mover).
Oracle truth-depth test: no useful gain (<= 2 pts at equal recall; worse with logged step) -> no depth test.
## Next
1. Evaluate/tune trust with a realistic step (REALSTEP=real offline; twin logging fix = truth pose in render callback) - TE/trust were fitted to a twin-only error; re-set TE (mover recall also falls).
2. epi floor-reflection allowance (rho lower bound below horizon) on tuning recs. 3. fix T7v truth at close range. 4. CONF/DEC trade-off: user decision.

# Design 054 status summary (as of 2026-11-29)

Summary of `longterm_map_design.md` (1303 lines, last section 17.30). Read-only digest: every number cites
section (§) and/or line (L) of that file. "Unclear" = the log does not say.
Levels: L1 = twin as is; L2 = odometry +2 % / 0.5 deg/m; L3 = odometry +5 % / 2 deg/m + random walk, ToF noise 3 cm,
5 % lost, 3 % wrong zones (§11.3 L236; L3 recording flags L1278).

## 1. Per step: current method, latest numbers, open problems

| Step | Current adopted method | Latest numbers (seeds, level, source) | Open problems |
|---|---|---|---|
| A route planning | A* on 5 cm grid, obstacle inflation 0.13 m, drop 0.21 m, replanned 1/s, waypoint 0.6 m ahead (§9 L144-145). Later extended by two-level routes and SMALL clusters (see D/E). | Truth map+pose, s2/s3: 20/20 reached, 0 collisions (before: 13/20); plan median ~55 us, max 0.67 ms (§9 L151-158). | None stated for A itself. |
| B mapping / SLAM | 2 m nodes + submaps, ToF loop match (coarse/fine, margin >= 0.12), 2-D pose graph (§10 L166-168); loop sigma 5 cm / 3 deg + chi2 consistency pruning (§10.1 L194); deterministic cell order + integer-shift speed-up (§12 L320-323); bias (deg/m unknown) + loop_mid, default on from v6 (§16.14 L650, §16.15); heading search +-40 deg until first loop (SLAM_BOOT_DEG), close_node only after >= 1 m (§16.26 L870); loop return LOOP_RETURN 3 m (§16.26 L861); Manhattan heading SLAM_MH (§17.9 L985, used from v14); odometry scale unknown + ToF scale-sharpness prior SLAM_SCALE (§17.11 L1029, L1035, used from v15). Note: MH and scale are switches "default off" in code, turned on in the twin runs (L985, L1029); whether code defaults changed is unclear. | L3 GV4 recordings: s8L3 node err after fit 4.9 / 12.5 cm (mean/max), heading 1.4 / 7.1 deg, 45 loops; s9L3 6.5 / 14.0 cm, 2.6 / 7.8 deg, 29 loops; s8 L1 4.7 / 10.1 cm, 1.0 / 10.4 deg (§17.28 L1279). v15 twin: L1 s8/s9 node err mean 3.6 / 3.5 cm, L2 3.5 / 3.4 cm; L3 s10/s11 5.8 / 4.6 cm (§17.11 L1044-1049). Replay with ToF scale: L1 3.9-5.1 cm, L2 3.8-5.3, L3 5.7-8.6 cm (L1038). Loop match 17-22 ms Mac (§12 L323). | Wall thickening 9-23 cm/side, mainly intra-node odometry error (§17.10b L1015, §17.11 L1022); L3 scale estimate ~0 vs truth ~0.017, L3 dominated by heading random walk (L1037, L1054); ~10 % stray obstacle points at truth pose, source unknown (§17.12 L1060); twin L1 scale estimate 0.050 vs ~0.072 truth (L1050). |
| C localisation (MCL) | 300 particles, beta 0.05, re-seed only after 8 bad updates at 1/10 weight, unknown cells scored as 5 cm, turn noise 0.04 (§11.6 L266-275, L290). Map fixed during MCL (§15 L385). | Formal s13/s14 x L1-L3: mean 3.4-4.6 cm, max 9.4-19.5 cm, 0 lost, truth in 2x spread 99-100 % (§11.7 L298-305); ~150 us/frame M1 (L308). In step D: p95 10-13 cm (§15.5 L446); in step F live: mean 4.4-6.9, p95 8.3-13.9 cm (§17.27 L1274). | Along-wall direction unobservable, only reported via spread (§11.7 L314). MCL uses the fixed base map; localising on the updated map left to step E (L385) - not revisited (unclear). |
| D navigate on own map | MCL + A* on own map + live map-update layer (§15 L376-385) + two-level route 0.13/0.10 m (v9, §15.1) + mid-waypoint arrival fix (v10) + tight route treats unseen as obstacle and lone clusters as unseen (v11) + clusters <= 3 cells as unseen (v12, NAV_LONE_MAX=3) (§15.4 L420-425). Later route changes from step E also apply to the step D grid: SMALL clusters 20x cost (§16.23 L815-817), NAV_DROP_MIN (§16.27 L917). | Formal v12 s19/s20 L1-L3: 70/72, 0 collisions (truth control 72/72) (§15.5 L445); both misses were L3 local-avoidance oscillation at a 0.54 m gap; reruns 12/12 (L453-455). On exploration maps (old v3 explore code, s23/s24): L1 21/24, L2 22/24, L3 3/24 (§16.12 L620-622). After kidnap reloc (L1): 50/57 goals, 0 collisions (§17.27 L1274). | Step D on maps from the current explore code not re-run (L3 3/24 result is from the bent v3 maps; unclear today). False obstacles off the route never cleared (§15.4 L436). L3 narrow-gap oscillation (L455). |
| E explore | Frontier explore on SLAM pose/grid (§16.2) with: open-unknown frontiers (§16.7 L524-531); blacklist with 120 s expiry + one retry round (§16.11); stop when no route (§16.12 L602); spin-safe (§16.13 L633); walked cells free/passable (v7 §16.17); goal snaps to start region (v8 §16.18); tight route through unknown (v9 §16.21); min forward speed 0.2 (v10 §16.22); SMALL clusters (v11 §16.23-24); loop return + boot +-40 deg (v12 §16.26); NAV_DROP_MIN 4 (v13 §16.27); + MH (v14), + scale (v15), + look at narrow passage (v16 §17.13), + try passage (v17 §17.15a), + try straight/keep, drop safety, seen-floor rule (v18/v18b/v18c §17.15c, §17.18 L1140). Branch nav-door-try; merge/default status unclear. | v17 (tuning seeds): s8 L1 95.5, s8 L2 95.1, s9 L1 95.6, s9 L2 94.5, s10 L3 89.1, s11 L3 92.2 % coverage (§17.15b L1108). v18b: s10 L3 68.3 %, s11 L3 81.9 % (§17.15d L1144-1145); v18c s10 L3 85.5 %, no fall (§17.18a L1153). Last FORMAL explore eval is old code (v3+): s21/s22 L1 83.4/80.6, L2 74.5/81.5, L3 33.7/43.1 % (§16.12 L607-613). | Doorway thickening = biggest coverage loss (§17.10b L1015); looking closer does not clear category-1 errors (§17.14 L1084); thin legs not mapped (§16.26 L893-896, §17.14 L1087); small low movables in ToF blind zone < ~0.5 m (§16.23 L797-799; contacts again §17.10b L1014, §17.11 L1053); one run per case cannot resolve 5-10 % (§17.15d L1145); no formal explore eval with current code (not stated anywhere after §16.12). |
| F kidnap relocalisation (= scenario 2) | Spin-to-spin: query spin vs every stored spin; camera landmark bearings propose (lm.py, CAMYAW=1, cam >= 2 votes, >= 1.5x second), ToF confirms with overlap scoring (OVL 1, OVF 0.5, min of both directions, f >= 0.8) (§17.25 L1238-1241, L1254). Live: reloc.py -> MCL_INIT spread 0.10 m / 5 deg (§17.27 L1272). | Formal s27/s28 (L1, unseen): 68 right of 74 within 1 m, near 5, WRONG 0, missed 4; heading max 3.7 deg, position max 7 cm (§17.25 L1255-1257). Tuning s8+s9: 56/3/0/5 (L1241). Cross-run offline s8<->s9: 52 right, 5 rough, 0 wrong, 10 missed (§17.27 L1271). Live twin L1, 20 kidnaps: 19 known, 1 correct "unknown", 18 within 0.13 m / 4.7 deg, 0 wrong (L1273). L3 (s8L3/s9L3, tuning): 28 right / 3 near / 3 WRONG / 10 missed (§17.28 L1280); with shift check DS=0: 28 / 2 / 2 / 12, L1 unchanged (§17.29 L1289). | L3 still 2-3 wrong (§17.28-17.30); whether DS=0 is adopted is not stated (unclear); retry after "unknown" not built; live formal seeds 29+ need new map runs (§17.27 L1275); match is 6-13 s/query in Python (L1271). |
| G camera place recognition / heading | No camera method adopted for small-drift correction (scenarios 1/3). Camera is used only as the proposer in step F. Supporting infrastructure adopted: camera pose = logged head (ToF) pose + fixed offset (§17.18 L1138, §17.18a L1148), render-time stamps GV4 (§17.23 L1211-1215). | Small-drift lines all failed (see list 2). GV4 s8: ToF SLAM position already ~5 cm median / 20 cm max, IMU heading exact, so "little left for the camera to correct" in scenarios 1/3 (§17.24 L1225, L1229). Bearing accuracy with sim-time stamps 0.31 deg median (L1216). | User: G must not be dropped (§17.14 L1075). Scenario 1/3 camera correction: no working method; 17.30 next idea is for F, not G. |

### Other named subsystems

| Subsystem | Status | Source |
|---|---|---|
| Map-update layer (counts in house frame, rules per prior cell state) | Adopted in step D | §15 L376-385 |
| Two-level routes 0.13 / 0.10 m, NAV_TIGHT | Adopted (v9) | §15.1 L395-396 |
| SMALL clusters (<= 3 cells, 3x + NAV_SMALL_K=20) | Adopted (vision-rs 84b59a0); movable contacts 0 in v11 six runs | §16.23 L815, §16.24 L832 |
| False drops: NAV_DROP_MIN 4 | Adopted (acd1eed) | §16.27 L917 |
| Twin balls rolling friction 0.002 | Adopted (microduck_rl 4c0cf451) | §16.23 L818 |
| Evaluator: overhangs (DUCK_TOP 0.32 m) not collisions | Adopted | §16.24 L841-845 |
| Narrow-passage scoring (<= 0.41 m wide and <= 2 cm deep = not penalised) | Adopted | §17.15a L1094 |
| Look at narrow passage (EXPLORE_LOOK) | Built, in v16+ runs; branch nav-door-look, default off | §17.13 L1068 |
| Try passage (EXPLORE_TRY, max 3) + drop safety (4480d93) + seen-floor gate 0.35 m (8699f52) | Built, in v17/v18 runs; v18 fell into stair hole before the fix | §17.15a, §17.15c, §17.18 L1139-1140 |
| Forbidden zones; tracking destinations | User needs recorded, not designed | §16.20 L755-757 |
| Camera render-time stamps (CAM_STAMP_LOG, log_cam2.py) | Adopted for recordings | §17.23 |

## 2. Tried and not adopted

| Method | Section | Reason |
|---|---|---|
| Adaptive loop search window (0.2-1.5 m, 8-60 deg) | §12 L327-331 | L3 still 0-1 loops, L1/L2 fewer loops; cause is bent submaps, not the window |
| ToF-only front end (scan-to-map every 10 cm) | §13 L341-347 | Creates 2-21 deg drift even with perfect odometry; kept, default off |
| Re-weighting loops by measured accuracy | §13 L350 | No effect |
| Stricter map obstacle rules (3,8 / 3,2 / 2,1 / 3,1) | §16.7 L511-522 | Fewer small false clusters but less true wall coverage; keep 2,2 |
| Explore tight route with unknown as obstacle (v2) | §16.10 L576 | Doorways to new areas are themselves unknown; replaced by v9 tight-through-unknown |
| bias_try (retry match with +-1..3 deg/m) | §16.14 L665-668 | s9/s10 L3 still 0 loops, L1 loops drop |
| Walked cells only passable (not cleared) | §16.17 L701 | Start cell obstacle still blocks |
| Loop-only odometry scale estimate | §17.11 L1030 | Scale barely observable from near loops; replaced by ToF scale-sharpness |
| ToF ray carving (pass-through as free evidence) | §17.11 L1027 | Erases table/desk legs and 7-8 cm objects |
| Distance down-weighting / far readings cannot override floor / one vote per node | §17.12 L1063-1066 | Doorways stay 0 cm; small objects lost; evidence is too sparse |
| ORB corners + essential matrix | §17.7 | Flat-colour twin images, planar floor; 1-6 of 66 found at 0 wrong |
| Floor top-view alignment (16-colour kappa) | §17.8 L980 | Gives heading only; no threshold with 0 wrong and useful recall |
| Insect snapshot / RIDF (single frame, scan, panorama) | §17.14 L1076-1081 | Recognition range < 0.5 m; panoramas not separable |
| Landmark map + prediction (sparse vertical edges, 17.17) | §17.17 L1127-1128 | Landmarks weakly repeatable; ~6/27 right |
| Predicted colour strip (unit / grad / CLEAN+gr scorers) | §17.18 L1154-1158 | Ratio threshold does not hold (s9 4-6 gross); "the strip line stops here" |
| con1 pixel parallax test | §17.19 L1164 | Uniform areas, unreliable flow; foot range error 75-90 % |
| TFIT, KLT + essential matrix | §17.19 L1170 | Hits bounds on periodic floor; only 15-30 tracks |
| COARSE alignment | §17.19 L1171 | Kept as default in con2 but "small gain only" |
| Bearings-only pose correction (corr.py) | §17.20 L1183-1185 | Best 27 % corrected, 41 % worse; not discriminative |
| Chained frame-to-frame shift; bundle-lite offsets | §17.21 L1190 | +-4 deg / unstable |
| Triangulated posts vs occupancy corners; trackmatch | §17.21 L1192-1196 | Accepted 17-18 %, all wrong; tracked edges are mostly not map corners |
| Camera landmark map (edges, BA) for correction | §17.22 L1202, L1206; §17.23 L1219 | Old data: 0 accepted; GV4: 11 % accepted, 4 of 5 wrong; gate not safe at this density |
| Wall-foot lines (colour test; ToF-confirmed) | §17.24 L1224, L1229 | Colour: precision 9 %; ToF-confirmed ~3 cm / 3-6 deg, no better than ToF SLAM + IMU |
| F: confirm against whole built map (evidence grid) | §17.25 L1249-1253 | 21 wrong at f >= 0.8 |
| F: room-shape range profile as second proposer | §17.26 L1261-1264 | Rescued 0 of 5 misses |
| F: one-direction ToF score | §17.26 L1265-1267 | 0 wrong only one step from 3 wrong; position errors 0.62-1.59 m |
| F: rotation pinning check; shift check DS = 0.25 | §17.29 L1287, L1290-1291 | Rotation useless; DS 0.25 margin is one threshold step (DS = 0 result favourable, adoption not stated) |
| F: neighbour-consistency check | §17.30 L1297-1300 | L3 still 3 wrong at DT 0.3-0.5; L1 loses right answers |

## 3. Superseded statements

| Line | Earlier statement (fragment) | Superseded by | What changed |
|---|---|---|---|
| L25 | "相机（头上）：孪生里还没有" | §17.2 L934 | Twin live camera exists (DUCK_SIM_CAMERAS=a) |
| L110 | G "等孪生里有相机" | §17.2 L933-934, §17.16a | Camera recordings and live camera used |
| L109 | F "开机重定位（只用 ToF）" | §17.25, §17.27 | F = camera proposes, ToF confirms |
| L80 | ToF-only spin, align to whole map by coarse grid | §17.25 L1249-1253 | Whole-map confirmation gave 21 wrong; spin-to-spin used |
| L81 | Recognise rooms by floor/wall appearance | §17.8 L980 | Floor top view gives heading, not place |
| L59 / L61 | Loop search "±0.3 米、±15°" | §10 L168; §16.26 L870 | +-0.5 m / +-20 deg; +-40 deg until first loop |
| L130, L170 | Twin odometry drift "约 0.3%" | §17.11 L1023 | Twin walk distance is short by ~7 % (ratio 0.929-0.933) |
| L188 | Loop constraint "（3 cm / 1.1 度）" | §10.1 L194 | 5 cm / 3 deg |
| L187-189 | "错的回环 ... 被当成很确定的约束"; "22 次接受里 5 次错（23%）" | §13 L348-349 | Accepted loops never at a wrong place; "wrong" = tail beyond 10 cm / 3 deg |
| L245 | s12 map "节点最终误差平均 3.4 cm" | §13 L339 | Rerun: 39 loops 7 wrong, 8.8 cm; 3.4 cm was luck (random point order) |
| L210 | Loop match median 14-17 ms | §12 L318, L323 | 62 ms at 58 nodes, then 17-22 ms after speed-up |
| L333 | Replay discrepancy "待核实" | §13 L337-338 | Replay verified identical to twin |
| L416 | Mid-waypoint arrival "修复方案待确认" | §15.4 L420 | Fixed in v10 |
| L483 | "L1 下最终误差约 9–17 cm，L2 约 20 cm；L3 时回环基本接不上，地图会弯" | §16.18 L734; §17.11 L1044-1047; §17.28 L1279 | L3 gets loops (35-53); v15 L1/L2 node err 3.4-3.6 cm; L3 4.9-6.5 cm |
| L599 | "SLAM 本身差（s9 L3 ... 朝向误差平均 21°，s8 L3 12°），地图弯了" | §16.18 L735; §17.28 L1279 | Main L3 cause was the route snapping bug; current SLAM at L3 1.4-2.6 deg mean, "NOT bent"; L1279 states the 12-21 deg records predate MH/scale/loop return |
| L624 | "L3 探索地图弯了（s22 L3 节点朝向平均错 15°），步骤 D 基本不能用" | §17.28 L1279 | Premise outdated; step D on current L3 maps not re-run (unclear) |
| L720 | "要靠 L3 自举（早点主动回起点接回环）" | §16.18 L735 | "L3 自举不必另做" ... then §16.22 L789 reopened it; §16.26 built loop return |
| L789, L833 | L3 loops are "运气" / "A not solved" | §16.26 L873-874; §17.10b L1012 | Loop return + boot +-40 deg closed first loop in both runs; MH prevents runaway (s9 31.9 -> 76.8 %) |
| L878 | Stair-hole "drop area drawn too big" | §16.27 L909 | Hole not too big; lone false drop cells close the corridor |
| L1001 | "不能确定是 MH 造成的还是路径不同" | §17.10b L1015 | Doorway loss unrelated to MH |
| L1028 | Proposal: scale as graph unknown | §17.11 L1030-1035 | Loop-only scale too weak; ToF scale-sharpness prior adopted |
| L1101 | Spin data limit (0.53 s frames) | §17.16a L1113 | New recordings every 0.12 s |
| L1104, L1114 | Thresholds cam >= 3 | §17.25 L1236, L1254 | cam >= 2 with overlap + CAMYAW, fixed before formal s27/28 |
| L1121 | Formal s25+26: right 42 of 59, missed 16 | §17.25 L1254-1257 | New method formal s27/28: 68 of 74, missed 4 (different seeds) |
| L1118 | Proposal: f only over points the stored spin could see | §17.25 L1238-1239 | Built as OVL scoring |
| L1129 | Next: dense predicted colour strip | §17.18 L1158 | Tried; strip line stopped |
| L1137 / L1126 | 17.17 assumed level camera (horizon row 320) | §17.18 L1137, §17.18a L1149 | Camera pitches -18.6 deg median |
| L1169 | Floor edges "ask for up to ~6 deg rotation corrections" | §17.20 L1179 | Mostly chamfer aliasing; bearings good to 0.3-0.5 deg |
| L1204 | Per-frame jitter cause unknown (not focal, not latency) | §17.22 L1207; §17.23 L1216 | Cause = logger receive timestamps; GV4 sim time 0.31 deg |
| L1159, L1226 | Next: scenarios 1/3 small drift first | §17.25 L1231 | User switched to scenario 2 (step F) |
| L1060 | ~10 % stray obstacle points "来源还没查清" | none | Still open |
| L1110 | "Open: what a try does when the thin route disappears" | §17.15c L1132 | TRY_STRAIGHT / TRY_KEEP built (d1705ee); whether it resolves this is not stated (unclear) |

## 4. Open items / next steps (latest sections)

1. F at L3: 2-3 wrong accepts remain; next idea (not built): check the query against the whole map's free space (SLAM grid), not spin by spin (§17.30 L1301-1303). DS = 0 shift check removes one L3 wrong at no L1 cost (§17.29 L1288-1289); adoption not stated.
2. F live: retry (move 0.5-1 m, spin again) after "unknown"; formal live eval on seeds 29+ needs new map runs (§17.27 L1275). Seeds 25-28 used; next formal 29+ (§17.25 L1258).
3. F evaluation: check pose error, not only "right/near" by spin distance (§17.26 L1267).
4. G small-drift (scenarios 1/3): no method; user insists G stays (§17.14 L1075). No next step stated after §17.24.
5. Explore: doorway thickening / stray points (§17.10b, §17.12 L1060); try behaviour when the thin route disappears (§17.15 L1110); thin legs (§16.26 L896); small low movables (§16.23).
6. Formal re-evaluation of the current explore stack and of step D on its maps: not stated as planned; last formal explore is §16.12 (old code).
7. User needs not designed: forbidden zones, tracking destinations (§16.20).
8. Real-robot items still open: odometry drift, ToF on glass/dark carpet, same-floor rooms, movable furniture (§7 L130-133).

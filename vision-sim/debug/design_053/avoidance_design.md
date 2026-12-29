# 设计 053：避障（第一阶段：局部避障 + 短时地图）

状态：草稿，等用户确认后才动手（2026-11-22）。

## 0. 目标与范围

- 目标：机器人跟随目标走动时（靠近、后退、绕开），不撞东西、不掉下台阶或桌边、不被卡住。
- 第一阶段只做"局部"：以机器人为中心的小地图，只记几十秒。
- 不在这一阶段做：全屋长期记忆、为保持视线而选路（设计 nav-memory，等这一阶段可用后另写设计）。
- 原则：
  - 停不停只看直接测距（ToF）和机器人自己走过的路，不看网络的判断。
  - 网络（地面/静止物体）只用来决定往哪边绕。
  - 没看到过的地方是"未知"，不是"空地"（unknown-is-not-evidence）。

## 1. 机器人上已有的（microduck 仓库，只读查过）

| 已有 | 内容 | 我们怎么用 |
|---|---|---|
| `tofd` + `kinematics/src/tof.rs` | 头上 8×8 ToF，45°×45°，15 Hz。每格已换算到躯干坐标，并分成 空 / 太近(<10 cm 不可信) / 地面 / 有东西（带水平距离） | 障碍和"确认过的地面"的主要来源 |
| `odometry` | 脚触地里程计 + IMU 航向；仿真里走 3.2 m 漂 9 mm | 把看到的东西记在地图上；记下自己走过的路 |
| `robot.move` | 速度命令 vx、vy（m/s）、vyaw（rad/s），躯干坐标；500 ms 收不到命令自动停（deadman） | 避障的输出 |
| `robot.look` | 给一个躯干坐标点，daemon 自己算转头 | 需要"看一眼前路"时用 |
| `scripts/duck-sim` | 官方数字孪生：同一套 robotd/tofd/mediad 程序，身体在 MuJoCo，默认场景是 6 个房间的公寓 | 验证用（见第 6 节） |

仓库文档写着 ToF 避障、地图都还没做（docs/ideas/autonomous_behavior.md）。

## 2. 三层结构（从最可靠到最灵活）

### 第 1 层：急停（最高优先级，最简单）
- 运动方向上（按机器人宽度 + 余量划出的通道），ToF 有"有东西"且水平距离 < 停止距离 → 不许往这个方向走，只许原地转或退。
- 悬空：一格 ToF 按几何本该打到地面，却没有回波，或回波远得多 → 当成可能的台阶/桌边，往那个方向同样不许走。
  - 注意：很黑的吸光地面也可能没有回波。宁可停下，也不冒险（只影响通行，不当成"那里有东西"记进地图）。
- 停止距离 = 机器人半径 + 速度 × 延迟（ToF 15 Hz + 处理，约 0.15 s）+ 制动余量。先猜 20–25 cm，在仿真里测出来。
- 最后一道保险：本体感觉（关节负载、IMU 冲击）发现撞上了 → 立刻停，并在地图上标记那里。

### 第 2 层：短时局部地图
- 以机器人为中心 3 m × 3 m，5 cm 一格（3600 格），用里程计平移/旋转。
- 每格记：
  - 障碍证据（ToF 打中，log-odds 累加）、最后一次看到的时间；
  - 确认过的地面（ToF 打到地面，或相机网络看到地面，分开记，相机的权重低）；
  - 自己走过（机器人脚踩过的格子：最可靠的"空地"）；
  - 动的东西（跟踪器的运动候选块投到地面上）：只记 1 秒，因为它会走开。
- 遗忘：障碍和地面 20 秒后淡出（数字待定），新观测总是覆盖旧记忆；有里程计漂移，所以越久越不可信。
- 相机补充"可走区域"：网络每个网络帧已经输出 160×90 的地面/静止物体类别；每一列从下往上找地面到哪里为止，用地面平面换算成距离，得到前方扇形里"到第一个非地面的距离"。CPU < 0.5 ms，不需要额外的 NPU。
  - 相机这一层只决定往哪边绕，不单独决定停（网络只在仿真里训练过，真实地板没验证）。

### 第 3 层：选速度（局部规划）
- 每帧从行为层拿到"想去哪"：
  - 跟随：保持和目标的距离在一个区间（例如 0.5–1.5 m，待定）；
  - 目标太近：后退；
  - 目标放弃（1 m 内来回 1 分钟）：停。
- 采样约 7 个转向 × 3 个速度 = 21 条候选，每条往前推 1 秒，查地图：
  - 碰到障碍、悬空，或进入"未知"格子超过停止距离 → 淘汰；
  - 打分 = 朝目标的进展 + 离障碍的余量 + 头还能看住目标（头关节不超限）− 和上一条命令的差别（防抖）。
- 后退：头和 ToF 看不到身后。只允许退回"自己走过的格子"或最近确认过的地面；否则只原地转，转到看得见的方向再走。
- 全都被淘汰 → 停，必要时原地转一圈看看。

## 3. 头的冲突（主要风险）

ToF 和相机都在头上，头在追目标，前进方向可能没人看。
- 跟随时机器人大多朝目标走，前路就在视野里，问题不大。
- 后退、侧移、绕开时看不到：靠地图和"自己走过的路"。
- 需要走进很久没看过的方向时，可以"看一眼"：用 robot.look 把头短暂转向前路（约 0.3–0.5 秒），再转回目标。代价是跟踪器这段时间看不到目标，要靠现有的"停止保持 / 惯性滑行"规则撑过去。
- 第一版建议：只有目标慢或静止时才允许看一眼；目标快时就只走已知的地方。

## 4. 算力（每帧，按 E 核时间 × 2.5–3 推算机器人）

| 部分 | 频率 | E 核估计 | 机器人估计 |
|---|---|---|---|
| ToF 64 格写进地图 | 15 Hz | < 0.05 ms | < 0.2 ms |
| 相机可走区域（160×90 网络结果） | 7.5 Hz | < 0.3 ms | < 1 ms |
| 地图平移/遗忘（3600 格） | 15 Hz | < 0.1 ms | < 0.3 ms |
| 21 条候选 × 20 步查表 | 15 Hz | < 0.05 ms | < 0.2 ms |
| 合计 | | < 0.5 ms | < 2 ms |

放在第 4 个核上（跟踪器之外的核），完全不影响跟踪器的 133 ms 预算。不需要 NPU。

## 5. 代码放哪

- 在 `vision-rs` 里新建一个 crate（暂名 `vnav`），纯 Rust、无依赖，和 vcore 一样。
- 不改 microduck 仓库。以后上机器人时，作为一个独立进程，通过 robotd 已有的 IPC（robot.move / robot.look / ToF 流 / 状态流）通信；接入机器人仓库要另开开发分支，并先问你。

## 6. 怎么验证

- 用官方数字孪生 `scripts/duck-sim`：同一套 robotd/tofd 程序，身体在 MuJoCo，公寓场景，有 ToF 仿真。
  - 要在这台 Mac 上本地编译、运行 microduck 的程序（会在仓库里生成编译产物 target/，不改源码）；不花 GPU 费用，不碰真机器人。
  - 先确认它在这台 Mac 上能跑起来、ToF 仿真数据对不对。
- 测试分三步：
  1. 只避障：在公寓里给一串随机目标点，让机器人自己走过去。记碰撞次数（MuJoCo 接触：躯干/腿碰到家具）、摔倒、卡住时间。
  2. 加悬空：桌面、台阶场景，掉下去必须是 0。
  3. 加跟随：场景里放一个按脚本移动的球，接上跟踪器（相机仿真画面），记目标在视野里的比例、碰撞、跟随距离。
- 评分只用没调过参数的场景和种子。
- 每个出错的情况都画图（俯视地图 + 机器人轨迹 + 相机画面），给出路径。

## 7. 真机上才能定的

- ToF 在真实地板、细椅子腿、玻璃/镜子、深色表面上的表现。
- 停止距离、机器人实际最大速度和制动距离。
- 相机网络在真实地板上分地面的效果。

## 8. 2026-11-22 孪生实测后的修改（用户确认）

- 官方走路网络 velstand 在孪生里只会前进（命令 >= 约 0.2，实际 0.06-0.13 m/s）和原地转；后退、侧移命令不动（robotd 原样下发，网络不响应）。
- 用户决定：目标太近或遇到障碍时，转身走开一段，同时头尽量保持让目标在视野里，然后转身回来；头转到极限目标仍不在视野里，就接受看不到。
- 所以选速度一层只在"前进 + 转向""原地转""停"之间选；不采样后退、侧移。机器人总是朝前走，前路大多在 ToF/相机视野里。

## 9. 2026-11-22 first twin results (vision-rs commit e322312)

- Corridor (2 goals past the stairwell): reached 2/2, 0 collisions, stairwell mapped as a drop and walked around.
  Before the map (ToF frame only) the duck fell into the stairwell: the drop beside its feet was out of view.
- ToF blind band: even at head_pitch 0.6 the nearest floor touch is ~0.22 m from the trunk; inside 0.3 m a cell
  crossed by beams that reached the floor ("clear") is accepted, across the body's half width only.
- Seed 1 (tuning), 10 random goals across rooms: reached 6/10, falls 0, 1 collision frame (side graze of the office
  box corner, ~1 cm, t=9.15 s). The 4 misses are goals behind a wall: the local heading choice cannot route through
  doorways - needs path planning on the map (belongs with the long-term map).
- Odometry drift: goals "reached" by odometry were 0.1-0.33 m off in truth after ~10 min / 78 m.
- vnav cost: median 55 us, max ~200 us per ToF frame on the M1 (robot est. < 1 ms).
- Images: vision-sim/samples/design_053/{r2,r_s1,r_s1_coll}.png

## 10. 2026-11-22 side clearance, body clearance, forgetting (user approved each change)

Scoring changed first: the 1 cm truth grid could not tell a graze from a near miss, and 4 cubes + 3 balls in the
apartment are free bodies the duck can push (the body server reports only the duck, so their live position is
unknown). Now: exact static footprints (truth_shapes.pkl, geom2d.sd), signed distance, movable objects listed apart
as "maybe". Zoom drawings: draw_event.py.

What the collisions were (seed 1, tuning): almost all while turning in place beside a wall. Turning in place is not
in place (the trunk drifts ~5 cm) and swings the front corners out to 0.103 m; the walking clearance was 0.11 m.
And walking past a corner leaves it beside/behind the body, where nothing was checked.

Changes (vision-rs vnav):
1. Walking clearance half_width 0.11 -> 0.13 m; blind-band unknown check 0.075 -> 0.095 m.
2. Body clearance: nearest known obstacle/drop within turn_r = 0.13 m (to the 5 cm cell's edge, which overstates
   nearness by 3-10 cm): no turning in place. Walk out along a heading within 30 deg of the present one that leads
   away (Escape), until 0.16 m clear. No such heading: turn in place at normal speed, front swinging away from
   the obstacle (TurnAway). A first version stood still instead (Hold): it waited ~60 s each time until the map
   forgot the obstacle - useless, and then it turned into the forgotten obstacle.
3. Forgetting by path length (3 m walked since last touched), not time; cells within 0.5 m of the robot are never
   forgotten (the ToF cannot re-check what is beside the body). Moved objects are overwritten by new sightings.
4. velstand ignores turn-in-place commands of 0.4 rad/s (the duck did not turn for 12 min): turns use 0.8.

Seed 1 (tuning) runs, exact scoring: original 6/10, 2 events, deepest 0.4 cm; +0.13 m 8/10, 9 events, 3.2 cm;
+Hold 2/10, 3 events, 1.5 cm; final 4/10, 2 events, 0.3 cm (the office cabinet corner, never in the ToF's view).
Goals reached vary 2-8 run to run on the same seed: it depends on whether the duck happens on the doorway.

Unseen seeds (evaluation, final version):
| seed | reached | falls | collision events | deepest | walked | vnav median / max |
| 2 | 8/10 | 0 | 0 | - | 56 m | 71 / 356 us |
| 3 | 5/10 | 0 | 1 | 0.6 cm (wall end wB_s, steering while escaping) | 84 m | 74 / 720 us |
Every miss is a goal behind a wall (the local planner does not route through doorways).
Odometry drift is visible in r_s3.png: after 84 m the robot's own map lies ~0.2-0.3 m south of the truth.
Images: samples/design_053/{r_s2,r_s3,r_s3_wall_wBs,r_s1f,r_s1b_wall_wG,r_s1b_wall_wBm,r_s1c_wall_wG,r_s1c_chair,r_s1d_console}.png

# The user's standing feedback on the vision work

Design
- Cues are supporting evidence. Combine them, with scene reasoning, on the same region. Almost no
  rule always holds. Never let a single cue decide, and never ship an unexplained hard threshold.
- Object and background are separate layers. Background lines and floor are clues to motion and edges.
- Multi-frame motion must not be lost. Use consecutive frames and background information.
- Single-frame network output is only a prior, a starting division. Whether something moves comes from frames.
- Prediction is where the search starts, not the answer. Match the object among new regions; if not
  found, ask why (merged with another region, hidden, faint, out of view) before anything else.
- Edges matter most for segmentation, but an edge alone proves nothing: check closure and inside/outside
  difference; distinguish floor lines from a region's own outline; shading edges are not outlines,
  yet "gradual means merge" alone is also wrong.
- Consistency across frames must hold; differences need a reason: distance, viewing angle, light.
- A pure network does not generalize enough; networks may assist concepts and reasoning.
- The floor is an approximation, not an exact plane.
- Light and shade lie over surfaces; they are not a surface class.
- Target: any single moving object, fastest one preferred, head and body following; deployed on the robot.

Process
- Rules must be 100% right or state explicit failure conditions. Rare cases may be recorded as accepted.
- More data is for training networks only, not for judging rules.
- Show the complete pipeline before changing code. Analyse bad frames after each evaluation.
- Do not run full evaluations while obvious errors remain. Judge by frame-by-frame true areas and by
  watching the video, not summary numbers or thresholds you made up. Picked runs are not evaluations.
- Say how long each evaluation will take. Ask before anything paid. Do not deploy to the robot unasked.
- After writing anything, have an independent subagent review it, and give it this file.

Faults the user caught that reviews should look for
Scoring that does not match the video; a metric that hides failures; checked result differing from
output; memory learned from a wrong first look; comparing an object with itself; one-frame decisions
presented as multi-frame; a fix aimed at one case that weakens another.
- The neural network is only an initial search, convenient but not assured. Get edge, colour and light
  analysis right without it first (100%, or with stated failure conditions); use it later for speed.
- If a human eye and brain can see the analysis is right, the algorithm must get it right. Whatever
  is visibly wrong is a bug, not a failure condition. Outlines must lie on this frame's real edges.

## 2026-11-02: 通用性要求
- 设计要尽可能通用：不针对测试场景写特例；每个数值都要说明来源，可以推导，也可以写成声明过、日后在真机上测量的物理假设。
- 只有理论上单靠视觉无法分辨的运动情形，才可以写成失效条件。实现上的限制（阈值、分割方法、窗口上限、分阶段推迟等）都算 bug，必须在设计里解决。
- 2026-11-02：分割和光流由神经网络提供（用户决定，取代"先不用网络"的要求，仅限分割和光流）。本地太慢或装不上时可用云端，每次付费前先问。网络只回答单帧能回答的问题；两个重叠区域是不是同一物体、谁在前，靠多帧证据决定。
- 2026-11-02：只能用过去帧来判断当前图像（因果），评估只看当时的输出。检测器和算法在 10 个 main_tracker 运行上调整，用同样 10 个世界的其他种子验收（用户确认）。
- 2026-11-02：检测器不能使用渲染器或任何仿真真值，只能从前后帧图像（加机器人自己的传感器）分析；真值只用于离线评估。检测器不逐像素判定，而是逐物体检查；解释不了再逐部分检查，部分只能按形状切分（轮廓凹处、固定在物体上的折痕或材料分界），不能被光影（影子边、高光、明暗交界、倒影）误导切分。
- 2026-11-02：分工——检测器只判断一个分割在前后帧是否解释得通、不通时大概在哪里和是什么性质，不需要给出正确分割；给出正确分割是搜索器的事。检测器不能漏报；背景的变化要考虑所有运动物体造成的遮挡和露出，解释不了时就如实报告"解释不了"，不能硬归到被检查的物体上。
- 例如：人眼能看见的细杆、低反差但仍可见的边、无纹理地面上的灰色遮挡物与影子（还有半影、连着投影物、光照方向等线索），都不是理论极限。

- 2026-11-04: Error criterion confirmed: the first few frames where the target is not yet found do not count;
  per frame, a wrong pixel counts only if it is more than 3 px inside or outside the true outline ("内外3行都ok").
  Holes, thin missing strips deeper than that, and separate far blobs count; one such pixel makes the frame wrong.
- 2026-11-04: A hole inside the chosen region (a target pixel not chosen but enclosed by chosen pixels) is an
  error even within 3 px of the outline.
- 2026-11-04 (later): changed back: within 3 px of the outline a hole is fine too; only depth from the true
  outline counts (more than 3 px inside or outside = wrong).

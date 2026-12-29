"""t5/score_follow.py RUN.jsonl [...] (design 055 T5 copy of t4/score_follow.py; T4 lines unchanged).
T5 additions: search episodes / hidden regions / ToF cues; 1 m / 1 min vetoes, frames refused by a ban, FALSE RE-LOCKS
(a new lock while the mover's truth centre is inside an active ban, house -> world by RUN.h2w); losses > 10 s inside
follow goals; acquisitions in explore / wait goals with the head scanning; lingering mover (tag _g_: t5/mover_g_sN.json):
when the rule fired after the linger started, where vs the circle centre. Fix: collisions are drawn at their own frame
(T4 drew a collision in the home goal at the nearest window frame = the wrong place).
--- t4 doc:
t4/score_follow.py RUN.jsonl [...]: score a design 055 T3/T4 follow run (vnav-twin FOLLOW=1, frame key "follow").
T4 additions (copy of t3/score_follow.py): in view also inside follow goals only, while walking, while retreating;
losses > 10 s count only closed losses (the open loss at the run end is reported apart); collision events with the
follow act at their start (wall hits while walking / retreating); give-way events of the mover (body_server
mover_state in RUN.mov.jsonl) and losses starting within 5 s of one; hold releases; head tracking error. Images to
RUNDIR/t4fail_TAG/.

Window = from the first acquisition to the end of the run, without the final "home" goal.
- in view: the mover is in the camera view (truth: half view 13.1 deg, <= 20 m, truth view blockers) = fake tracker in_view
- locked: the fake tracker is locked
- re-see: after the mover leaves the view, time until it is in view again (losses ending with the run counted as open)
- distance robot-mover (truth centres): p10/p50/p90, share within 0.8-5 m, minimum
- estimate error: |estimate mode - truth|, both in the robot's odometry frame (truth carried with the frame's
  truth <-> odometry pair), by seen / unseen 0-5 / 5-15 / > 15 s
- collisions: design_053/score_run.py (penalised events)
Failures (loss > 10 s, penalised collision) are drawn to RUNDIR/t3fail_TAG/*.png: truth map grey, robot path black
(20 s before .. 10 s after, darker = later), mover path orange, estimate mode blue dots (in world), viewpoints green,
robot red circle at the start of the episode."""
import sys, os, json, math, subprocess
from pathlib import Path
import numpy as np, cv2

D53 = Path("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053")
T = np.load(D53 / "truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
def rel(p, q):
    dx, dy = q[0] - p[0], q[1] - p[1]; c, s = math.cos(p[2]), math.sin(p[2])
    return [c * dx + s * dy, -s * dx + c * dy, wrap(q[2] - p[2])]
def comp(p, d):
    c, s = math.cos(p[2]), math.sin(p[2])
    return [p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], wrap(p[2] + d[2])]


def score(run):
    R = [json.loads(l) for l in open(run)]
    R = [f for f in R if "follow" in f and f["follow"] is not None]
    tag = Path(run).name.replace(".jsonl", "")
    acq = [k for k, f in enumerate(R) if f["follow"].get("on")]
    if not acq:
        print(f"== {tag}: no acquisition in {len(R)} frames"); return None
    k0 = acq[0]
    W = [f for f in R[k0:] if f["follow"].get("kind") not in ("home",)]
    t = np.array([f["sim_t"] for f in W]); dt = np.diff(t, append=t[-1])
    iv = np.array([bool(f["follow"]["in_view"]) for f in W]); lk = np.array([bool(f["follow"]["locked"]) for f in W])
    on = np.array([bool(f["follow"]["on"]) for f in W])
    mv = [f["follow"].get("mover_w") for f in W]
    dist = np.array([math.hypot(m[0] - f["truth"][0], m[1] - f["truth"][1]) if m else np.nan for f, m in zip(W, mv)])
    T_all = dt.sum()
    sh = lambda m: (dt * m).sum() / T_all
    # losses (in view -> out)
    losses = []
    k = 0
    while k < len(W):
        if not iv[k] and k > 0 and iv[k - 1]:
            j = k
            while j < len(W) and not iv[j]: j += 1
            losses.append((k, j, t[min(j, len(W) - 1)] - t[k], j >= len(W)))
            k = j
        else:
            k += 1
    durs = [l[2] for l in losses if not l[3]]
    open_loss = [l[2] for l in losses if l[3]]
    act = [f["follow"].get("act") for f in W]
    kind = [f["follow"].get("kind") for f in W]
    msk = lambda cond: np.array([cond(a, k) for a, k in zip(act, kind)])
    def share_in(m):
        tt = (dt * m).sum()
        return ((dt * (m & iv)).sum() / tt if tt > 0 else float("nan")), tt
    iv_fol, t_fol = share_in(msk(lambda a, k: k == "follow"))
    iv_walk, t_walk = share_in(msk(lambda a, k: a == "Walk"))
    iv_ret, t_ret = share_in(msk(lambda a, k: a == "Retreat"))
    iv_stand, t_stand = share_in(msk(lambda a, k: a in ("Stand",) or (a or "").startswith("Turn")))
    n_ret = len({json.dumps(f["follow"]["retreat"]["t0"]) for f in W if f["follow"].get("retreat")})
    hold_rel = [f["follow"]["hold_rel"] for f in W if f["follow"].get("hold_rel")]
    herr = [abs(f["follow"]["head"]["j"] - f["follow"]["head"]["cmd"]) for f in W if f["follow"].get("head")]
    hlim = [abs(f["follow"]["head"]["cmd"]) >= 1.39 for f in W if f["follow"].get("head")]
    blind_drops = sum(1 for a, b in zip(W[:-1], W[1:]) if a["follow"].get("blind") is not None and b["follow"].get("blind") is None and b["follow"].get("vp_h") is None)
    # mover give-way events (body_server T4 mover_state [mode, waits, detours, throughs]) from RUN.mov.jsonl
    gw_t = []
    try:
        MV = [json.loads(l) for l in open(run[:-6] + ".mov.jsonl")]
        ms = [(m["sim_t"], m["movables"].get("mover_state")) for m in MV if m.get("movables") and m["movables"].get("mover_state")]
        gw_counts = ms[-1][1][1:] if ms else None
        gw_t = [a[0] for a, b in zip(ms[:-1], ms[1:]) if b[1][1] > a[1][1] or b[1][3] > a[1][3]]
    except Exception:
        gw_counts = None
    res_gw_t = gw_t
    loss_gw = sum(1 for l in losses if l[2] > 10 and any(0 <= t[l[0]] - g <= 5 for g in gw_t))
    # estimate error
    err = {"seen": [], "u0-5": [], "u5-15": [], "u>15": []}
    for f in W:
        fo = f["follow"]; e = fo.get("est"); m = fo.get("mover_w")
        if not e or not m: continue
        tg = comp(f["odom"], rel(f["truth"], [m[0], m[1], 0.0]))
        d = math.hypot(e["mode"][0] - tg[0], e["mode"][1] - tg[1])
        u = fo.get("unseen", -1)
        key = "seen" if fo.get("obs") else ("u0-5" if u < 5 else "u5-15" if u < 15 else "u>15")
        err[key].append(d)
    sc = subprocess.run([sys.executable, str(D53 / "score_run.py"), run], capture_output=True, text=True).stdout
    try:
        ev_t = json.loads(sc.split(" at t=")[1].split(",", 1)[0].split("]")[0] + "]") if " at t=" in sc else []
    except Exception:
        ev_t = []
    ev_act = []
    for te in ev_t:
        kk = min(range(len(R)), key=lambda i: abs(R[i]["t"] - te))
        ev_act.append((te, R[kk]["follow"].get("act") or R[kk]["follow"].get("kind")))
    pen = [l.strip() for l in sc.splitlines() if "PENALISED" in l]
    pen_t = [float(l.split("t=")[1].split("-")[0]) for l in pen]
    npen_line = [l.strip() for l in sc.splitlines() if "penalised collision events" in l]
    acts = {}
    for f in W:
        a = f["follow"].get("act") or f["follow"].get("kind")
        acts[a] = acts.get(a, 0) + 1
    nvp = sum(1 for a, b in zip(W[:-1], W[1:]) if b["follow"].get("vp_h") and b["follow"].get("vp_h") != a["follow"].get("vp_h"))
    walked = sum(math.hypot(b["truth"][0] - a["truth"][0], b["truth"][1] - a["truth"][1]) for a, b in zip(W[:-1], W[1:]))
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")
    fin = np.isfinite(dist)
    res = dict(tag=tag, T=T_all, t_acq=t[0] - R[0]["sim_t"], in_view=sh(iv), locked=sh(lk), following=sh(on),
               resee_med=q(durs, 50), resee_p90=q(durs, 90), n_loss=len(losses), n_loss10=sum(1 for l in losses if l[2] > 10 and not l[3]), open_loss=open_loss,
               iv_fol=iv_fol, t_fol=t_fol, iv_walk=iv_walk, t_walk=t_walk, iv_ret=iv_ret, t_ret=t_ret, n_ret=n_ret, iv_stand=iv_stand,
               hold_rel=hold_rel, herr=q(herr, 50), hlim=(float(np.mean(hlim)) if hlim else float("nan")), blind_drops=blind_drops,
               gw=gw_counts, loss_gw=loss_gw, ev_act=ev_act,
               d10=q(dist[fin], 10), d50=q(dist[fin], 50), d90=q(dist[fin], 90), in_band=sh(fin & (dist >= 0.8) & (dist <= 5.0)),
               dmin=float(np.nanmin(dist)), close045=float((dt * (fin & (dist < 0.45))).sum()),
               err={k: (len(v), q(v, 50), q(v, 90)) for k, v in err.items()}, pen=len(pen), acq=W[-1]["follow"].get("n_acq"),
               giveup=W[-1]["follow"].get("n_giveup"), nvp=nvp, walked=walked, acts=acts,
               filt=sum(f["follow"].get("filt", 0) for f in W), _gw_t=res_gw_t)
    print(f"== {tag}: window {T_all:.0f} s from first acquisition at +{res['t_acq']:.0f} s; acquisitions {res['acq']}, give-ups {res['giveup']}, following {res['following']:.0%}")
    print(f"  T4: in view in follow goals {res['iv_fol']:.1%} ({res['t_fol']:.0f} s), walking {res['iv_walk']:.1%} ({res['t_walk']:.0f} s), standing/turning {res['iv_stand']:.1%}, retreating {res['iv_ret']:.1%} ({res['t_ret']:.0f} s, {n_ret} retreats); open loss at end {[round(x) for x in open_loss]}")
    print(f"  T4: hold releases {len(hold_rel)} {dict((k, hold_rel.count(k)) for k in set(hold_rel))}, head |j-cmd| median {res['herr']:.3f} rad, cmd at limit {res['hlim']:.1%}, blind viewpoint drops {blind_drops}")
    print(f"  T4: mover give-way [waits, detours, pass-throughs] {gw_counts}; losses > 10 s starting within 5 s of a give-way {loss_gw}; collision events with act {ev_act}")
    print(f"  in view {res['in_view']:.1%}  locked {res['locked']:.1%}  losses {len(losses)} (>10 s: {res['n_loss10']}), re-see median {res['resee_med']:.1f} s p90 {res['resee_p90']:.1f} s")
    print(f"  distance p10/50/90 {res['d10']:.2f}/{res['d50']:.2f}/{res['d90']:.2f} m, within 0.8-5 m {res['in_band']:.1%}, min {res['dmin']:.2f} m, time < 0.45 m {res['close045']:.1f} s")
    print("  estimate error (n, median, p90 m): " + ", ".join(f"{k} {v[0]} {v[1]:.2f} {v[2]:.2f}" for k, v in res["err"].items()))
    print(f"  viewpoints set {nvp}, walked {walked:.1f} m, ToF points kept out of SLAM {res['filt']}, acts {acts}")
    print(f"  {npen_line[0] if npen_line else 'no score_run line'}")
    for l in pen: print("   " + l[:160])
    # failure drawings
    fails = [("loss", W[l[0]]["t"], W[l[0]]["sim_t"], l[2]) for l in losses if l[2] > 10 and not l[3]] + [("collision", tt, None, 0) for tt in pen_t]
    out = Path(__import__("os").environ.get("FAILDIR", str(Path(run).parent))) / f"t4fail_{tag}"
    h2w = None
    try:
        h2w = [float(v) for v in open(run[:-6] + ".h2w").read().split(",")]
    except Exception:
        pass
    pngs = []
    out.mkdir(exist_ok=True)
    for kind, tw, ts, du in fails + [("overview", W[0]["t"], None, W[-1]["t"] - W[0]["t"])]:
        # T5 fix: a collision is found in all frames R (W leaves out the home goal: a home collision was drawn at the
        # last window frame, the wrong place); losses and the overview in W as before
        FR = R if kind == "collision" else W
        ka = min(range(len(FR)), key=lambda i: abs(FR[i]["t"] - tw))
        t0, t1 = FR[ka]["t"] - 20, FR[ka]["t"] + max(10, du + 5)
        seg = [f for f in R if t0 <= f["t"] <= t1]
        S_ = 80; im = np.full((int(6.2 * S_), int(8.2 * S_), 3), 255, np.uint8); X0, Y1 = -4.1, 3.1
        P_ = lambda x, y: (int((x - X0) * S_), int((Y1 - y) * S_))
        py, px = np.mgrid[0:im.shape[0], 0:im.shape[1]]
        tj = np.clip(((Y1 - py / S_ - ty0) / tres).astype(int), 0, occ.shape[0] - 1); ti = np.clip(((X0 + px / S_ - tx0) / tres).astype(int), 0, occ.shape[1] - 1)
        im[occ[tj, ti]] = (190, 190, 190)
        for i in range(1, len(seg)):
            a, b = seg[i - 1], seg[i]
            g = int(200 * (1 - i / len(seg)))
            cv2.line(im, P_(*a["truth"][:2]), P_(*b["truth"][:2]), (g, g, g), 2)
            ma, mb = a["follow"].get("mover_w"), b["follow"].get("mover_w")
            if ma and mb:
                cv2.line(im, P_(*ma), P_(*mb), (0, 140, 255), 2)
            e = b["follow"].get("est")
            if e and i % 3 == 0:
                wpt = comp(b["truth"], rel(b["odom"], [e["mode"][0], e["mode"][1], 0.0]))
                cv2.circle(im, P_(wpt[0], wpt[1]), 2, (255, 80, 0), -1)
            pc = ((b["follow"].get("srch") or {}).get("portal") or {}).get("c")
            if pc and h2w and i % 5 == 0:
                c_, s2 = math.cos(math.radians(h2w[2])), math.sin(math.radians(h2w[2]))
                cv2.drawMarker(im, P_(h2w[0] + c_ * pc[0] - s2 * pc[1], h2w[1] + s2 * pc[0] + c_ * pc[1]), (200, 0, 200), cv2.MARKER_DIAMOND, 9, 2)
            vp = b["follow"].get("vp_h")
            if vp and h2w:
                c, s = math.cos(math.radians(h2w[2])), math.sin(math.radians(h2w[2]))
                cv2.drawMarker(im, P_(h2w[0] + c * vp[0] - s * vp[1], h2w[1] + s * vp[0] + c * vp[1]), (0, 170, 0), cv2.MARKER_CROSS, 10, 2)
        r0 = FR[ka]["truth"]
        cv2.circle(im, P_(r0[0], r0[1]), 7, (0, 0, 230), 2)
        cv2.line(im, P_(r0[0], r0[1]), P_(r0[0] + 0.4 * math.cos(r0[2]), r0[1] + 0.4 * math.sin(r0[2])), (0, 0, 230), 2)
        m0 = FR[ka]["follow"].get("mover_w")
        # T5: bans (house -> world) as red circles
        bl = (FR[ka]["follow"].get("t5") or {}).get("bans") or []
        if bl and h2w:
            c, s_ = math.cos(math.radians(h2w[2])), math.sin(math.radians(h2w[2]))
            for b in bl:
                cv2.circle(im, P_(h2w[0] + c * b[0] - s_ * b[1], h2w[1] + s_ * b[0] + c * b[1]), int(b[2] * S_), (0, 0, 200), 1)
        if m0: cv2.circle(im, P_(*m0), 7, (0, 140, 255), 2)
        cv2.putText(im, f"{tag} {kind} at t={tw:.0f}s ({du:.0f} s) window {t0:.0f}-{t1:.0f}", (5, 15), 0, 0.5, (0, 0, 0), 1)
        cv2.putText(im, "robot black (dark=late), mover orange, estimate blue, viewpoint green, T5 hidden region magenta, ban red", (5, 32), 0, 0.42, (0, 0, 0), 1)
        p = out / (f"{kind}_t{tw:.1f}.png" if kind == "collision" else f"{kind}_t{tw:.0f}.png" if kind != "overview" else "overview.png")
        cv2.imwrite(str(p), im); pngs.append(str(p))
    for p in pngs: print(("  fail image " if "overview" not in p else "  overview ") + p)
    t5_lines(R, W, t, iv, lk, dt, losses, [f["follow"].get("kind") for f in W], h2w, tag, res)
    res["pngs"] = pngs
    return res


_VB = None
def _blocked(a, q):
    """truth view blockers (as the fake tracker / t4/check/budget.py)"""
    global _VB
    if _VB is None:
        b = open("/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin", "rb").read(); nl = b.index(b"\n")
        hd = json.loads(b[:nl]); _VB = (hd, np.frombuffer(b[nl + 1:], np.uint8).reshape(hd["h"], hd["w"]))
    hd, C = _VB
    n = int(max(abs(q[0] - a[0]), abs(q[1] - a[1])) / (hd["res"] * 0.5)) + 1
    for k in range(1, n):
        f = k / n; i = int((a[0] + f * (q[0] - a[0]) - hd["x0"]) / hd["res"]); j = int((a[1] + f * (q[1] - a[1]) - hd["y0"]) / hd["res"])
        if 0 <= i < hd["w"] and 0 <= j < hd["h"] and C[j, i]: return True
    return False


def review_lines(R, W, t, iv, dt, losses, fol, res):
    """T4 review metrics: follow-goal time budget (t4/check/budget.py categories, truth), in view within the
    unblocked-and-reachable time, P(in view at +1 s | in view and moving), re-see without give-way losses"""
    H = math.radians(float(os.environ.get("FOLLOW_HALF", "13.1")))
    cats = ["in view", "blocked/far", "beyond reach", "aim wrong (estimate)", "aim ok, head/body lag", "hold on empty spot"]
    c = dict.fromkeys(cats, 0.0); n = 0.0; reach_t = 0.0; reach_iv = 0.0
    for f, d in zip(W, dt):
        fo = f["follow"]
        if fo.get("kind") != "follow" or not fo.get("mover_w"): continue
        n += d; head = fo.get("head"); bb = fo["brg_t"]
        blk = fo["dist_t"] > 20 or _blocked(f["truth"][:2], fo["mover_w"])
        reach = not blk and abs(bb) <= (1.40 if head else 0.0) + H
        if reach:
            reach_t += d; reach_iv += d * bool(fo["in_view"])
        if fo["in_view"]: k = "in view"
        elif blk: k = "blocked/far"
        elif not reach: k = "beyond reach"
        else:
            e = fo.get("est"); od = f["odom"]; k = None
            if e and e.get("hold"):
                m = fo["mover_w"]; tr = f["truth"]
                dx, dy = m[0] - tr[0], m[1] - tr[1]; cc, ss = math.cos(tr[2]), math.sin(tr[2]); bx, by = cc * dx + ss * dy, -ss * dx + cc * dy
                C2, S2 = math.cos(od[2]), math.sin(od[2]); tx, ty = od[0] + C2 * bx - S2 * by, od[1] + S2 * bx + C2 * by
                if math.hypot(e["mode"][0] - tx, e["mode"][1] - ty) > 0.5: k = "hold on empty spot"
            if k is None:
                aim = fo.get("aim")
                if aim is None and e: aim = math.atan2(e["mode"][1] - od[1], e["mode"][0] - od[0])
                k = "aim wrong (estimate)" if aim is None or abs(wrap(aim - (od[2] + bb))) > H else "aim ok, head/body lag"
        c[k] += d
    # P(in view at +1 s | in view and moving > 0.1 m/s), frames in follow goals
    num = den = 0
    j = 0
    for i, f in enumerate(W):
        if not (fol[i] and iv[i] and (f["follow"].get("spd_t") or 0) > 0.1): continue
        while j < len(W) and t[j] < t[i] + 1.0: j += 1
        if j >= len(W): break
        den += 1; num += bool(iv[j])
    # re-see without losses that start within 5 s after a mover give-way (review: the detour circles at 2.5 rad/s)
    gw_t = res.get("_gw_t") or []
    durs_ng = [l[2] for l in losses if not l[3] and not any(0 <= t[l[0]] - g <= 5 for g in gw_t)]
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")
    res.update(budget={k: v / max(n, 1e-9) for k, v in c.items()}, iv_reach=reach_iv / max(reach_t, 1e-9), reach_share=reach_t / max(n, 1e-9),
               p_keep1=num / max(den, 1), resee_ng=(q(durs_ng, 50), q(durs_ng, 90), len(durs_ng)))
    print("  REVIEW budget (follow goals, truth): " + ", ".join(f"{k} {100 * v / max(n, 1e-9):.1f}%" for k, v in c.items()))
    print(f"  REVIEW: in view within unblocked-and-reachable time {res['iv_reach']:.1%} (that time = {res['reach_share']:.1%} of follow goals); P(in view at +1 s | in view, moving) {res['p_keep1']:.1%} (n {den}); re-see without give-way losses median {res['resee_ng'][0]:.1f} s p90 {res['resee_ng'][1]:.1f} s (n {res['resee_ng'][2]})")


def t5_lines(R, W, t, iv, lk, dt, losses, kind, h2w, tag, res):
    """T5 metrics (frames with follow.t5 only)"""
    fol = np.array([k == "follow" for k in kind])
    l10_fol = sum(1 for l in losses if l[2] > 10 and not l[3] and fol[l[0]])
    review_lines(R, W, t, iv, dt, losses, fol, res)
    T5 = [f["follow"].get("t5") for f in W]
    if not any(T5):
        print(f"  T5: losses > 10 s inside follow goals {l10_fol} (no T5 frames)")
        return
    last = [x for x in T5 if x][-1]
    def to_w(b):
        c, s = math.cos(math.radians(h2w[2])), math.sin(math.radians(h2w[2]))
        return (h2w[0] + c * b[0] - s * b[1], h2w[1] + s * b[0] + c * b[1])
    # new locks (all frames R) and whether the mover was inside an active ban then
    relock_in, relock_all = [], 0
    for a, b in zip(R[:-1], R[1:]):
        if not a["follow"].get("locked") and b["follow"].get("locked"):
            relock_all += 1
            bl = (b["follow"].get("t5") or {}).get("bans") or []
            m = b["follow"].get("mover_w")
            if bl and m and h2w:
                for bb in bl:
                    wc = to_w(bb)
                    if math.hypot(m[0] - wc[0], m[1] - wc[1]) < bb[2]:
                        relock_in.append(round(b["t"], 1))
    vetoes = [(round(f["t"], 1), f["follow"]["t5"]["bans"][-1]) for f in R if (f["follow"].get("t5") or {}).get("veto")]
    sr = [f["follow"].get("srch") for f in W]
    lbl = {}
    for f, x in zip(W, sr):
        if x:
            lbl[x["lbl"]] = lbl.get(x["lbl"], 0) + 1
    # acquisitions in explore / wait goals with the head off the middle (the scan)
    acq_scan = sum(1 for a, b in zip(R[:-1], R[1:]) if not a["follow"].get("on") and b["follow"].get("on") and b["follow"].get("kind") in ("frontier", "wait")
                   and abs(((b["follow"].get("head") or {}).get("j") or 0.0)) > 0.2)
    acq_kind = {}
    for a, b in zip(R[:-1], R[1:]):
        if not a["follow"].get("on") and b["follow"].get("on"):
            acq_kind[b["follow"].get("kind")] = acq_kind.get(b["follow"].get("kind"), 0) + 1
    res.update(t5_loss10_fol=l10_fol, vetoes=vetoes, relock_in=relock_in, n_search=last.get("n_search"), n_portal=last.get("n_portal"), n_cue=last.get("n_cue"),
               n_vetoed=last.get("n_vetoed"), acq_scan=acq_scan, acq_kind=acq_kind, srch_lbl=lbl)
    print(f"  T5: losses > 10 s inside follow goals {l10_fol}; search episodes {last.get('n_search')}, hidden regions walked to {last.get('n_portal')}, ToF cues {last.get('n_cue')}; search frames {lbl}")
    print(f"  T5: acquisitions by goal kind {acq_kind}, of them in frontier/wait with the head scanning {acq_scan}")
    print(f"  T5: vetoes (1 m / 1 min) {len(vetoes)} at {[v[0] for v in vetoes]} ban {[v[1] for v in vetoes]}; frames refused by a ban {last.get('n_vetoed')}; new locks {relock_all}, FALSE RE-LOCKS inside a ban {len(relock_in)} {relock_in}")
    if "_g_s" in tag:
        sd = tag.split("_g_s")[1]
        try:
            mv = json.load(open(f"/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/mover_g_s{sd}.json"))["linger"]
        except Exception:
            mv = None
        if mv:
            c = mv["centre"]
            dc = [(f["t"], math.hypot(f["follow"]["mover_w"][0] - c[0], f["follow"]["mover_w"][1] - c[1])) for f in R if f["follow"].get("mover_w")]
            ins = [x[0] for x in dc if x[1] < mv["r"] + 0.05]
            l0 = ins[0] if ins else None
            l1 = next((x[0] for x in dc if l0 is not None and x[0] > l0 + 5 and x[1] > 1.0), None)
            for tv, b in vetoes:
                print(f"  T5 linger: circle centre {c[0]:.2f},{c[1]:.2f} r {mv['r']}, lingering t={l0} .. {l1}; veto at t={tv} = {tv - l0 if l0 else float('nan'):.0f} s after the linger start; ban centre in world {tuple(round(v, 2) for v in to_w(b)) if h2w else None} ({math.hypot(to_w(b)[0] - c[0], to_w(b)[1] - c[1]) if h2w else float('nan'):.2f} m from the circle centre)")
            if not vetoes:
                print(f"  T5 linger: lingering t={l0} .. {l1}: NO veto")
            res.update(linger=(l0, l1))


if __name__ == "__main__":
    for r in sys.argv[1:]:
        score(r)

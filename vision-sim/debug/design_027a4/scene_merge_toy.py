"""Design check for 027a v5, scene layer: are the faces of a box, the lit and dark halves of a ball,
one surface? Real frames from the simulated worlds where the main tracker outlines only a part.

From the target's largest region, each neighbouring region is judged with two independent cues,
each a likelihood ratio "same object" vs "something else":
  colour: same material lit differently keeps its colour mix (chromaticity); compared in units of
          the noise of the two region means;
  motion: parts of one object move together; the neighbour's shift (camera taken out) against the
          seed's shift, in units of their measured uncertainties.
Each piece takes its most likely explanation: joined when 'same object' wins (prior 1/2). Scored against ground truth: cover and
extra, seed alone (what the tracker does now) versus merged.

  python debug/design_027a4/scene_merge_toy.py
"""

import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import heldout as H  # noqa: E402
import track_sim as T  # noqa: E402

ALPHA = 1e-3
USE_MOTION_SPLIT = False  # pixel-level split: tried, cuts uniform interiors (see log)
NOISE_THRESHOLDS = '--fixed-edges' not in sys.argv
SUPERPIXELS = '--no-superpixels' not in sys.argv
S = np.diag([1.0, -1.0, -1.0])
RUNS = [('pulsing_light_wood', 300), ('wood_circle', 300), ('tile_fast', 301), ('walker_on_wood', 300),
        ('tile_approach', 301), ('wood_fast', 300), ('plain_crossing', 300), ('stop_and_go', 300)]
FRAMES = range(20, 180, 20)


def frames_of(name, seed, wanted):
    """Render the world as carry_test does; yield (k, rgb_prev, rgb, H prev->now, truth mask)."""
    p, edit, kind, rgba, size, change = H.WORLDS[name]
    m = T.build_model(rgba, edit)
    geom = H.set_target(m, kind, rgba, size)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key('STAND').qpos
    mujoco.mj_forward(m, d)
    h = T.Head(m, d)
    mujoco.mj_forward(m, d)
    seg = mujoco.Renderer(m, height=IMG_H, width=IMG_W)
    seg.enable_segmentation_rendering()
    rng = np.random.default_rng(seed)
    on = H.pulsing_light if change is True else H.walking_shape(geom) if change == 'walk' else None
    Rp, prev = None, None
    for k in range(max(wanted) + 1):
        t = k / 15
        d.mocap_pos[1] = T.SCENARIOS[p](t)
        if on:
            on(m, t)
        mujoco.mj_forward(m, d)
        rgb = np.clip(h.rgb().astype(np.float32) + rng.normal(0, 3, (IMG_H, IMG_W, 3)), 0, 255).astype(np.uint8)
        seg.update_scene(d, camera=h.cam)
        s = seg.render()
        truth = (s[..., 0] == geom) & (s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        R = h.R()
        rel = np.eye(3) if Rp is None else S @ R.T @ Rp @ S
        Rp = R
        Hm = h.K @ rel @ np.linalg.inv(h.K)
        if k in wanted and prev is not None:
            yield k, prev, rgb, Hm, truth
        prev = rgb
        h.target = h.home + np.array([.08 * np.sin(.7 * t), .25 * np.sin(.5 * t)])
        for _ in range(3):
            h.servo_tick()
            mujoco.mj_kinematics(m, d)
    seg.close()
    h.renderer.close()


def edge_thresholds(rgb, prev_w):
    """Canny's two thresholds from this frame's own noise, not constants.

    Noise size: the median absolute difference of two frames (camera taken out) is 0.954 sqrt(2)
    sigma for Gaussian noise; the median is not moved by the few pixels that really changed. Then
    a picture of pure noise of that size goes through the same blur and Sobel (L1, as Canny uses):
    low threshold = what noise exceeds at rate alpha; high threshold = about the largest value noise
    reaches over a whole picture, so an edge that starts somewhere is real."""
    valid = prev_w.sum(2) > 0
    d = np.abs(rgb.astype(np.float32) - prev_w.astype(np.float32))[valid]
    sigma = float(np.median(d)) / (0.954 * math.sqrt(2)) + 1e-3
    rng = np.random.default_rng(0)  # a fixed noise picture: the thresholds depend only on sigma
    noise = np.clip(128 + rng.normal(0, sigma, rgb.shape[:2]), 0, 255).astype(np.uint8)
    n = cv2.GaussianBlur(noise, (5, 5), 0).astype(np.float32)
    g = (np.abs(cv2.Sobel(n, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(n, cv2.CV_32F, 0, 1))).ravel()
    return float(np.quantile(g, 1 - ALPHA)), float(np.quantile(g, 1 - 1.0 / g.size))


SP_STEP = 8  # px between superpixel centres: ~ (2 x 3.9)^2 px, a few independent samples per piece


def superpixels(soft, sigma, step=SP_STEP, iters=5):
    """SLIC-like superpixels, vectorised: each pixel goes to the nearest of the 9 centres around its
    grid cell. Distance: colour in units of the pixel noise (per channel, after the 5x5 blur, ~sigma/2.5)
    plus space in units of the grid step, one step costing as much as 1 sigma in each of 3 channels. So a
    colour difference beyond noise draws the border, in flat areas the pieces stay compact."""
    h, w = soft.shape[:2]
    img = soft.astype(np.float32)
    s_c = max(sigma / 2.5, 0.5)
    gy, gx = (h + step - 1) // step, (w + step - 1) // step
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy0, cx0 = (yy // step).astype(int), (xx // step).astype(int)
    # centres: position and colour per grid cell
    py = (np.arange(gy, dtype=np.float32)[:, None] * step + step / 2).repeat(gx, 1).clip(0, h - 1)
    px_ = (np.arange(gx, dtype=np.float32)[None] * step + step / 2).repeat(gy, 0).clip(0, w - 1)
    col = img[py.astype(int), px_.astype(int)]
    for _ in range(iters):
        best = np.full((h, w), np.inf, np.float32)
        lab = np.zeros((h, w), np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = np.clip(cy0 + dy, 0, gy - 1), np.clip(cx0 + dx, 0, gx - 1)
                dc = ((img - col[ny, nx]) ** 2).sum(2) / s_c ** 2
                ds = ((yy - py[ny, nx]) ** 2 + (xx - px_[ny, nx]) ** 2) / step ** 2 * 3
                d = dc + ds
                better = d < best
                best[better] = d[better]
                lab[better] = (ny * gx + nx)[better]
        n = np.bincount(lab.ravel(), minlength=gy * gx).astype(np.float32)
        ok = n > 0
        for arr, val in ((py, yy), (px_, xx)):
            s = np.bincount(lab.ravel(), val.ravel(), gy * gx)
            arr.ravel()[ok] = s[ok] / n[ok]
        for c in range(3):
            s = np.bincount(lab.ravel(), img[..., c].ravel(), gy * gx)
            col[..., c].ravel()[ok] = s[ok] / n[ok]
    return lab


def regions(rgb, thresholds=(25, 70), sigma=None):
    """Over-segmentation: Canny (3 channels) splits; edge pixels go to the nearest region. With sigma,
    also split by superpixels, so a gap in an edge does not join an object to everything around it."""
    soft = cv2.GaussianBlur(rgb, (5, 5), 0)
    lo, hi = thresholds
    edges = np.max([cv2.Canny(soft[..., c], lo, hi) for c in range(3)], axis=0) > 0
    n, lab = cv2.connectedComponents((~edges).astype(np.uint8), connectivity=4)
    _, idx = cv2.distanceTransformWithLabels(edges.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    # nearest non-edge pixel's label for each edge pixel
    flat = lab.ravel()
    nz = np.flatnonzero(~edges.ravel())
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx.ravel()[nz]] = flat[nz]
    lab = np.where(edges, lut[idx], lab)
    if sigma is None:
        return lab
    sp = superpixels(soft, sigma)
    combo = lab.astype(np.int64) * (sp.max() + 1) + sp
    # each connected piece of each (edge region, superpixel) pair is one region
    out = np.zeros(lab.shape, np.int32)
    _, inv = np.unique(combo, return_inverse=True)
    inv = inv.reshape(lab.shape)
    diff = np.zeros(lab.shape, bool)
    diff[:, 1:] |= inv[:, 1:] != inv[:, :-1]
    diff[1:] |= inv[1:] != inv[:-1]
    n, cc = cv2.connectedComponents((~diff).astype(np.uint8), connectivity=4)
    # border pixels (where the label changes) go to their own pair's nearest interior piece
    _, idx = cv2.distanceTransformWithLabels(diff.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    nz = np.flatnonzero(~diff.ravel())
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx.ravel()[nz]] = cc.ravel()[nz]
    out = np.where(diff, lut[idx], cc)
    return same_material(rgb, out, lab, sigma)


def same_material(rgb, pieces, edge_lab, sigma):
    """First level of explanation: adjacent pieces inside one edge region are one material when
    their colour mix (chromaticity: brightness, i.e. shading, left out) agrees within noise - the same
    colour test as between object parts, log LR > 0. Rebuilds large pieces with strong evidence and
    keeps apart materials of any size ratio (a small ball inside a large background region)."""
    import heapq
    n = int(pieces.max()) + 1
    flat = pieces.ravel()
    px = rgb.reshape(-1, 3).astype(np.float64) + 1.0
    tot = px.sum(1)
    # group sums: pixel count, chromaticity sums, brightness sum - a merged group is judged by its own
    # pooled statistics, so a tiny noisy piece cannot bridge two different materials
    cnt = np.bincount(flat, minlength=n).astype(np.float64)
    chs = np.stack([np.bincount(flat, px[:, i] / tot, n) for i in range(2)], 1)
    brs = np.bincount(flat, tot, n)
    nbrs = [set() for _ in range(n)]
    for a, b, ea, eb in ((pieces[:, 1:], pieces[:, :-1], edge_lab[:, 1:], edge_lab[:, :-1]),
                         (pieces[1:], pieces[:-1], edge_lab[1:], edge_lab[:-1])):
        m = (a != b) & (ea == eb)  # adjacent, inside the same edge region
        for x, y in np.unique(np.sort(np.stack([a[m], b[m]], 1), 1), axis=0):
            nbrs[x].add(y)
            nbrs[y].add(x)
    def ll(i, j):
        si = sigma / max(brs[i] / cnt[i], 1.0) / math.sqrt(max(1.0, cnt[i] / 3.9 ** 2))
        sj = sigma / max(brs[j] / cnt[j], 1.0) / math.sqrt(max(1.0, cnt[j] / 3.9 ** 2))
        var = si ** 2 + sj ** 2 + 0.005 ** 2
        d2 = float(((chs[i] / cnt[i] - chs[j] / cnt[j]) ** 2).sum() / var)
        return -0.5 * d2 - math.log(2 * math.pi * var) + math.log(0.25)
    # most similar pair first; a pair is re-judged with current group statistics before merging
    heap = [(-ll(i, j), i, j) for i in range(n) if cnt[i] > 0 for j in nbrs[i] if j > i]
    heapq.heapify(heap)
    alive = cnt > 0
    root = np.arange(n)
    while heap:
        neg, i, j = heapq.heappop(heap)
        if -neg <= 0:
            break
        if not (alive[i] and alive[j]):
            continue
        cur = ll(i, j)
        if abs(cur + neg) > 1e-9:  # statistics changed since queued: queue again with the current value
            heapq.heappush(heap, (-cur, i, j))
            continue
        # merge j into i
        cnt[i] += cnt[j]; chs[i] += chs[j]; brs[i] += brs[j]
        alive[j] = False
        root[j] = i
        nbrs[i] |= nbrs[j]
        nbrs[i] -= {i, j}
        for k in nbrs[j]:
            nbrs[k].discard(j)
            if k != i:
                nbrs[k].add(i)
        for k in nbrs[i]:
            heapq.heappush(heap, (-ll(i, k), min(i, k), max(i, k)))
    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x
    root = np.array([find(x) for x in range(n)])
    return root[pieces]


def split_two_materials(rgb, lab):
    """A region that holds two materials (a low-contrast gap let it leak) is split in two.

    Only the colour mix (chromaticity) is used, never brightness: shading on one material does not
    split it. Two clusters are two materials when the mixture of their colours is bimodal, i.e. the
    means are more than 2 pooled standard deviations apart (a two-Gaussian mixture of equal spread
    is bimodal exactly beyond that); in practice tested against the one-material value of the
    within-cluster variance share, 1 - 2/pi. Each colour cluster's connected pieces become regions."""
    out = lab.copy()
    nxt = lab.max() + 1
    px = rgb.astype(np.float32) + 1.0
    ch = px[..., :2] / px.sum(2, keepdims=True)
    for r in np.unique(lab):
        m = lab == r
        n = int(m.sum())
        if n < 200:
            continue
        c = ch[m].reshape(-1, 2).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
        _, lbl, centres = cv2.kmeans(c, 2, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        lbl = lbl.ravel()
        if min((lbl == 0).sum(), (lbl == 1).sum()) < 3.9 ** 2 * 4:
            continue  # a cluster smaller than a few independent samples: noise, not a material
        dist = float(np.linalg.norm(centres[0] - centres[1]))
        if dist <= 0:
            continue
        # Two materials or one? Along the line joining the two cluster centres, splitting a single
        # Gaussian in two leaves a within-cluster share of the variance of 1 - 2/pi (0.363); two
        # separate materials leave much less. Split only when the share is below that by more than
        # its sampling error (n_eff independent samples), at alpha.
        axis = (centres[1] - centres[0]) / dist
        proj = c @ axis
        share = float(sum(proj[lbl == v].var() * (lbl == v).sum() for v in (0, 1)) / (proj.var() * len(proj) + 1e-12))
        n_eff = max(2.0, n / 3.9 ** 2)
        null = 1 - 2 / math.pi
        if share >= null * (1 - 3.29 * math.sqrt(2 / n_eff)):
            continue
        spread = math.sqrt(((c - centres[lbl]) ** 2).sum(1).mean() / 2)
        cl = np.zeros(lab.shape, np.int32)
        cl[m] = lbl + 1
        # Step or ramp? Pixels whose colour lies in the middle third between the two centres: a
        # material step (blurred by sigma 1.1 px) puts about 0.95 px of them per unit of boundary
        # length, plus pure pixels pushed there by noise; a lighting ramp puts a large share there.
        u = (c - centres[0]) @ (centres[1] - centres[0]) / dist ** 2
        n_mid = int(((u > 1 / 3) & (u < 2 / 3)).sum())
        boundary = int(((cl[:, 1:] != cl[:, :-1]) & (cl[:, 1:] > 0) & (cl[:, :-1] > 0)).sum()
                       + ((cl[1:] != cl[:-1]) & (cl[1:] > 0) & (cl[:-1] > 0)).sum())
        p_noise = 2 * 0.5 * math.erfc((dist / 3) / (max(spread, 1e-6) * math.sqrt(2)))
        expected_step = 0.95 * boundary + n * p_noise
        # a step: the middle count stays within what a step allows (Poisson, at alpha)
        if n_mid > expected_step + 3.29 * math.sqrt(max(expected_step, 1.0)):
            continue  # a ramp: light changing over one material, not two materials
        for v in (1, 2):
            k, parts = cv2.connectedComponents((cl == v).astype(np.uint8), connectivity=4)
            for i in range(1, k):
                out[parts == i] = nxt
                nxt += 1
    return out


def chroma_stats(rgb, mask, sigma):
    px = rgb[mask].astype(np.float64) + 1.0
    c = px[:, :2] / px.sum(1, keepdims=True)
    n_eff = max(1.0, mask.sum() / (3.9 ** 2))  # independent samples (blur correlation length)
    mean = np.median(c, 0)
    # noise of the chromaticity of one pixel, propagated from the pixel noise at this brightness
    s = sigma / max(px.sum(1).mean(), 1.0)
    return mean, s / math.sqrt(n_eff), float(px.mean())


def shift_of(prev_w, rgb, mask, r=12):
    """Integer shift of a region's patch from the camera-warped previous frame to now, and a crude
    uncertainty (1 px, the integer step)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tpl = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    img = cv2.cvtColor(prev_w, cv2.COLOR_RGB2GRAY).astype(np.float32)
    img = np.pad(img, r, mode='edge')[y0:y1 + 2 * r, x0:x1 + 2 * r]
    if m.sum() < 30 or tpl.std() < 1:
        return None
    res = cv2.matchTemplate(img, tpl, cv2.TM_SQDIFF, mask=m.astype(np.float32))
    my, mx = np.unravel_index(int(np.argmin(res)), res.shape)
    return np.array([r - mx, r - my], float)


def target_shift(rgb, prev_w, truth):
    """The target's shift since the last frame (camera taken out), from its own appearance. In the
    real system this is the target track's motion; here the true outline gives the template."""
    # reach: the object's own size. Moved further than itself in one frame, which earlier picture
    # belongs to which now is no longer decided by its appearance (and a fixed reach cut fast
    # targets: wood_fast moves 32 px per frame)
    ys, xs = np.nonzero(truth)
    v = shift_of(prev_w, rgb, truth, int(max(np.ptp(ys), np.ptp(xs))) + 1)
    v = np.zeros(2) if v is None else v
    # the per-piece search must contain the target's own motion
    REACH[0] = max(R_SEARCH, int(np.abs(v).max()) + 2)
    return v


def split_by_motion(rgb, prev_w, region, truth, sigma):
    """Keep the part of the region that moves with the target. Per pixel (5x5 mean of squared
    residuals, n_eff ~ 1.6), 'moved with the target' vs 'stayed still' at alpha; pixels where
    neither wins (no texture) follow the nearest decided pixel."""
    v = target_shift(rgb, prev_w, truth)
    if np.hypot(*v) < 1:
        return region  # the target did not move: motion cannot separate it
    shifted = cv2.warpAffine(prev_w, np.float32([[1, 0, v[0]], [0, 1, v[1]]]), (IMG_W, IMG_H))
    g = lambda a: a.astype(np.float32).mean(2)
    e_mov = cv2.blur((g(rgb) - g(shifted)) ** 2, (5, 5))
    e_sta = cv2.blur((g(rgb) - g(prev_w)) ** 2, (5, 5))
    var = 2 * sigma ** 2 / 3  # grey of 3 channels, difference of two frames
    n_eff = 25 / 3.9 ** 2
    llr = (e_sta - e_mov) * n_eff / (2 * var)
    thr = math.log(1 / ALPHA)
    moving = region & (llr > thr)
    still = region & (llr < -thr)
    if not moving.any() or not still.any():
        return region
    # undecided pixels: nearest decided label
    decided = (moving | still).astype(np.uint8)
    _, idx = cv2.distanceTransformWithLabels(1 - decided, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    lut_m = np.zeros(idx.max() + 1, bool)
    flat = np.flatnonzero(decided.ravel())
    lut_m[idx.ravel()[flat]] = moving.ravel()[flat]
    keep = region & lut_m[idx]
    # the piece of it that holds most of the target
    k, parts = cv2.connectedComponents(keep.astype(np.uint8), connectivity=4)
    if k <= 1:
        return region
    best = np.argmax([((parts == i) & truth).sum() for i in range(1, k)]) + 1
    return parts == best


def ramp_or_step(rgb, a_mask, b_mask, sigma):
    """log LR 'same surface' vs 'different things' from the brightness profile across the shared
    boundary. Near/far difference ratio: a blurred step (sigma_b 1.1 px) is nearly complete within
    +-1.5 px (ratio 0.83); a lighting ramp grows linearly (ratio 0.3). Same surface: ramp or crease
    (step), half each; different things: step."""
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32)
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    touch = cv2.dilate(a_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & b_mask
    ys, xs = np.nonzero(touch)
    if len(xs) < 8:
        return 0.0
    mag = np.hypot(gx[ys, xs], gy[ys, xs]) + 1e-6
    nx, ny = gx[ys, xs] / mag, gy[ys, xs] / mag
    def at(d):
        return cv2.remap(grey, (xs + d * nx).astype(np.float32)[None], (ys + d * ny).astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    near, far = np.abs(at(1.5) - at(-1.5)), np.abs(at(5) - at(-5))
    use = far > 3 * sigma  # only where there is a brightness change worth reading
    if use.sum() < 8:
        return 0.0
    rho = float(np.clip(near[use] / far[use], 0, 1.5).mean())
    n_eff = max(1.0, use.sum() / 3.9)
    sd = max(float(np.std(near[use] / far[use])), 0.05) / math.sqrt(n_eff)
    def g(mu):
        return math.exp(-0.5 * ((rho - mu) / sd) ** 2)
    same = 0.5 * g(0.3) + 0.5 * g(0.83)
    diff = g(0.83)
    return math.log(max(same, 1e-300)) - math.log(max(diff, 1e-300))


def judge(rgb, prev_w, lab, seed_mask, cand_mask, sigma):
    """log likelihood ratio 'same object' vs 'something else', colour and motion."""
    ca, sa, _ = chroma_stats(rgb, seed_mask, sigma)
    cb, sb, _ = chroma_stats(rgb, cand_mask, sigma)
    var = sa ** 2 + sb ** 2 + (0.005) ** 2  # + illumination colour variation over an object (declared)
    d2 = float(((ca - cb) ** 2).sum() / var)
    ll_colour = -0.5 * d2 - math.log(2 * math.pi * var) + math.log(0.25)  # vs uniform over a 0.5x0.5 chroma square
    return ll_colour + ramp_or_step(rgb, seed_mask, cand_mask, sigma), explained_by_motion(rgb, prev_w, seed_mask, cand_mask, sigma, V_TARGET[0])


R_SEARCH = 24  # px: the tracker's search reach per frame
REACH = [R_SEARCH]  # this frame's reach: at least the target's own shift + 2
V_TARGET = [None]  # the target's shift this frame (set per frame from the true outline: ideal track)
TARGET_REF = [None]  # the target's whole extent (ideal track): its motion model error is measured
                     # over all of it, not over the piece the growth happened to start from


def sse_map(rgb, prev_w, mask):
    """Sum of squared differences of the region's pixels now against the previous frame (camera
    taken out) shifted by every v within the reach: index [R - vy, R - vx]."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    r = REACH[0]
    tpl = rgb[y0:y1, x0:x1].astype(np.float32)
    img = np.pad(prev_w.astype(np.float32), ((r, r), (r, r), (0, 0)), mode='edge')[y0:y1 + 2 * r, x0:x1 + 2 * r]
    m = np.repeat(mask[y0:y1, x0:x1].astype(np.float32)[..., None], 3, axis=2)
    return cv2.matchTemplate(img, tpl, cv2.TM_SQDIFF, mask=m)


def explained_by_motion(rgb, prev_w, seed_mask, cand_mask, sigma, v_target=None):
    """log LR: the candidate's pixels are explained by moving with the target, against the other
    explanations - it stayed where it is (floor, background, a still thing: the previous frame there
    is what it was), or it is something moving some other way (averaged over all shifts in reach,
    not the best one: a texture-less piece fits many shifts and so proves nothing either way).
    Every piece of the picture has to be explained by something."""
    ref = seed_mask if TARGET_REF[0] is None else TARGET_REF[0]
    seed_sse = sse_map(rgb, prev_w, ref)
    r = REACH[0]
    if v_target is None:
        my, mx = np.unravel_index(int(np.argmin(seed_sse)), seed_sse.shape)
        v_seed = (r - mx, r - my)
    else:  # the target's own motion: in the real system from its track
        v_seed = (int(round(v_target[0])), int(round(v_target[1])))
    n_seed = float(ref.sum()) * 3
    # model error measured, not set: how well the target's own motion explains the target
    var = max(float(seed_sse[r - v_seed[1], r - v_seed[0]]) / n_seed, 2 * sigma ** 2)
    # Pixels whose earlier place (for any shift in reach) lies where the previous frame saw nothing
    # (picture border, camera warp) say nothing: they are left out.
    seen = cv2.erode((prev_w.sum(2) > 0).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)
    cand_mask = cand_mask & seen
    if cand_mask.sum() < 3.9 ** 2:
        return 0.0  # too little seen in both frames: no motion evidence either way
    sse = sse_map(rgb, prev_w, cand_mask)
    # neighbouring pixels are not independent (blur, and model errors spread over a surface):
    # one independent sample per correlation length squared
    ll = -0.5 * sse / var / 3.9 ** 2  # common normalising terms cancel in the ratios
    # moving with the target: its shift, give or take the 1 px of integer shifts and of perspective
    # between faces at different angles
    win = ll[r - v_seed[1] - 1:r - v_seed[1] + 2, r - v_seed[0] - 1:r - v_seed[0] + 2]
    wm = float(win.max())
    with_target = wm + math.log(float(np.exp(win - wm).mean()))
    still = float(ll[r, r])
    m = float(ll.max())
    other = m + math.log(float(np.exp(ll - m).mean()))  # log of the average over all shifts
    alt = max(still, other) + math.log(0.5 * math.exp(still - max(still, other)) + 0.5 * math.exp(other - max(still, other)))
    return with_target - alt


def grow_surface(rgb, prev_w, lab, seed_id, surface, sigma, old_gate=False):
    """Every piece touching the target's surface takes its most likely explanation: it joins when
    'part of the target' beats 'still / something moving otherwise' (log odds > 0). Pieces are judged
    again whenever the surface grows, so a piece that first touched only a weak link is not lost. The
    1 - alpha standard belongs to claiming which object is the target, not to each piece.

    Prior: what the piece's surroundings are. The share of its outline that touches the target
    against the share that touches anything else (+1/2 each, Jeffreys): a sliver enclosed by the target
    is most likely target, a piece that only grazes it most likely not. A small piece carries little
    colour or motion evidence, so its neighbours decide; a large one is decided by its own evidence.
    No size cut-off. old_gate: the earlier rule (prior 1/2, 1 - alpha per merge, pieces under 20 px
    skipped), kept only to draw the comparison."""
    surface = surface.copy()
    merged, changed = [seed_id], True
    k3 = np.ones((3, 3), np.uint8)
    while changed:
        changed = False
        ring = cv2.dilate(surface.astype(np.uint8), k3).astype(bool) & ~surface
        for nb in np.unique(lab[ring]):
            if nb in merged:
                continue
            cand = lab == nb
            if cand.sum() > 40 * surface.sum():
                continue  # a neighbour much larger than the object: background, not a face
            if old_gate and cand.sum() < 20:
                continue
            llc, llm = judge(rgb, prev_w, lab, surface, cand, sigma)
            if old_gate:
                prior, join = 0.0, math.log((1 - ALPHA) / ALPHA)
            else:
                outline = cv2.dilate(cand.astype(np.uint8), k3).astype(bool) & ~cand
                b_t = float((outline & surface).sum())
                prior, join = math.log((b_t + 0.5) / (outline.sum() - b_t + 0.5)), 0.0
            if prior + llc + llm > join:
                surface |= cand
                merged.append(nb)
                changed = True
    return surface, merged


def main():
    print('world / frame | truth px | seed: cover extra | merged: cover extra | merged regions')
    totals = {'seed_ok': 0, 'merged_ok': 0, 'n': 0}
    for name, seed in RUNS:
        for k, prev, rgb, Hm, truth in frames_of(name, seed, set(FRAMES)):
            if truth.sum() < 200:
                continue
            prev_w = cv2.warpPerspective(prev, Hm, (IMG_W, IMG_H))
            sigma = float(np.median(np.abs(rgb.astype(np.float32) - prev_w.astype(np.float32)))) / 0.954 / math.sqrt(2) + 0.5
            thr = edge_thresholds(rgb, prev_w) if NOISE_THRESHOLDS else (25, 70)
            V_TARGET[0] = target_shift(rgb, prev_w, truth)
            TARGET_REF[0] = truth
            lab = split_two_materials(rgb, regions(rgb, thr, sigma if SUPERPIXELS else None))
            ids, counts = np.unique(lab[truth], return_counts=True)
            seed_id = ids[np.argmax(counts)]
            surface = lab == seed_id
            if USE_MOTION_SPLIT:
                surface = split_by_motion(rgb, prev_w, surface, truth, sigma)
                lab = lab.copy()
                rest = (lab == seed_id) & ~surface
                lab[rest] = lab.max() + 1  # the part that does not move with the target is another region
            surface, merged = grow_surface(rgb, prev_w, lab, seed_id, surface, sigma)
            def score(mask):
                return (mask & truth).sum() / truth.sum(), (mask & ~truth).sum() / max(1, mask.sum())
            sc, se = score(lab == seed_id)
            mc, me = score(surface)
            ok = lambda c, e: c >= 0.9 and e <= 0.1
            totals['n'] += 1
            totals['seed_ok'] += ok(sc, se)
            totals['merged_ok'] += ok(mc, me)
            print(f'{name:20s} {k:3d} | {int(truth.sum()):6d} | {sc:.2f} {se:.2f} | {mc:.2f} {me:.2f} | {len(merged)}   (edge thresholds {thr[0]:.0f}/{thr[1]:.0f})', flush=True)
    print(f"\neye-ok (cover >= 0.9, extra <= 0.1): seed alone {totals['seed_ok']}/{totals['n']}, merged {totals['merged_ok']}/{totals['n']}")


if __name__ == '__main__':
    main()

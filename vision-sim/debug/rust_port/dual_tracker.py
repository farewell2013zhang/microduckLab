"""Rust port check (2026-11-21): the Python NetTracker drives the sim as always; the Rust tracker (vision-rs vpy) gets
the very same inputs every frame and its state is compared with Python's. Writes one JSON line per frame to
DUAL_LOG: which parts differ (none when equal).

  python debug/rust_port/dual_run.py kind world:seed      (kind seq|held -> record_runs.py, real -> realistic_worlds)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/MicroduckLab/vision-rs"))
import vpy  # noqa: E402
vpy.set_threads(int(os.environ.get("VPY_THREADS", "1")))

import motion_net as MN  # noqa: E402
import net_tracker as NT  # noqa: E402

_last_up = {}
_orig_up = MN.upsample_decision


def _spy_upsample(p, light, size):
    out = _orig_up(p, light, size)
    _last_up["args"] = (p, light, size)
    return out


MN.upsample_decision = _spy_upsample


class DualTracker(NT.NetTracker):
    def __init__(self, K, **kw):
        super().__init__(K, **kw)
        self.rs = vpy.Tracker(np.ascontiguousarray(K, np.float64))
        self.log = open(os.environ["DUAL_LOG"], "w")
        self.first = None
        if os.environ.get("DUAL_DUMP"):
            np.ascontiguousarray(K, np.float64).tofile(os.environ["DUAL_DUMP"] + ".K")

    def update(self, rgb, R_prev_to_curr, detect=True, H=None, blobs=None, up=None, object_map=None, fovea=None, light_map=None,
               cam_t=None, cam_t_cov=None, net=None):
        import time as _t0
        _tp = _t0.perf_counter()
        obs = super().update(rgb, R_prev_to_curr, detect=detect, H=H, blobs=blobs, up=up, object_map=object_map, fovea=fovea,
                             light_map=light_map, cam_t=cam_t, cam_t_cov=cam_t_cov, net=net)
        py_ms = (_t0.perf_counter() - _tp) * 1000
        diff, dev = {}, {}

        def fdev(key, a, b):  # float deviation, recorded apart from the decisions
            a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
            d = float(np.abs(a - b).max()) if a.size else 0.0
            if d > 0:
                dev[key] = max(dev.get(key, 0.0), d)
            if d > 1e-3:
                diff[key] = d
        rn = None
        if net is not None:
            p, light, size = _last_up["args"]
            m2, l2 = vpy.upsample_decision(np.ascontiguousarray(p, np.float64), np.ascontiguousarray(light, np.float32), size[0], size[1])
            if not np.array_equal(m2 > 0, net["mask"]):
                diff["net_mask"] = int(((m2 > 0) != net["mask"]).sum())
            fdev("net_light", l2, net["light"])
            rn = {"mask": np.ascontiguousarray(net["mask"], np.uint8), "light": np.ascontiguousarray(net["light"], np.float32),
                  "q_lo": np.ascontiguousarray(net["q_lo"], np.float32), "light_lo": np.ascontiguousarray(net["light_lo"], np.float32)}
        H_ = np.ascontiguousarray(H if H is not None else np.eye(3), np.float64)
        import time as _t
        rgb_c = np.ascontiguousarray(rgb)
        if os.environ.get("DUAL_DUMP"):
            # replay file for the Rust bench: per frame a header (frame, has_net, h, w, nh, nw) then the inputs
            with open(os.environ["DUAL_DUMP"], "ab") as fd:
                hh, ww = rgb_c.shape[:2]
                nh, nw = (rn["q_lo"].shape if rn is not None else (0, 0))
                np.array([self.frame_no, rn is not None, hh, ww, nh, nw], np.int32).tofile(fd)
                rgb_c.tofile(fd); H_.tofile(fd); np.array([up[0], up[1]], np.float64).tofile(fd)
                if rn is not None:
                    rn["mask"].tofile(fd); rn["light"].tofile(fd); rn["q_lo"].tofile(fd); rn["light_lo"].tofile(fd)
        t0 = _t.perf_counter()
        st, u, v, sc, half = self.rs.update(rgb_c, H_, (float(up[0]), float(up[1])), rn)
        rs_ms = (_t.perf_counter() - t0) * 1000
        if st != obs.state:
            diff["state"] = [obs.state, st]
        elif st == "track":
            fdev("uv", [obs.u, obs.v], [u, v])
            if half != obs.half_size:
                diff["half"] = [int(obs.half_size), half]
            if sc != obs.score:
                diff["score"] = [obs.score, sc]
        if self.tracking != self.rs.tracking:
            diff["tracking"] = [self.tracking, self.rs.tracking]
        pm, rm = self.object_mask, self.rs.object_mask
        if (pm is None) != (rm is None):
            diff["mask_none"] = [pm is None, rm is None]
        elif pm is not None and not np.array_equal(pm > 0, rm > 0):
            diff["mask_px"] = int(((pm > 0) != (rm > 0)).sum())
        pb = self.bg_pts.reshape(-1, 2)
        rb = self.rs.bg_pts
        if pb.shape != rb.shape:
            diff["bg_n"] = [len(pb), len(rb)]
        else:
            fdev("bg_pts", pb, rb)
        pt = self.tg_pts.reshape(-1, 2)
        rt = self.rs.tg_pts
        if self.tracking and self.rs.tracking:
            if pt.shape != rt.shape:
                diff["tg_n"] = [len(pt), len(rt)]
            else:
                fdev("tg_pts", pt, rt)
            fdev("vel", self.vel, self.rs.vel)
            if self.misses != self.rs.misses or self.still_frames != self.rs.still_frames:
                diff["counts"] = [self.misses, self.still_frames, self.rs.misses, self.rs.still_frames]
        pc = self.lite_cands
        rc = self.rs.cands
        if len(pc) != len(rc):
            diff["cands_n"] = [len(pc), len(rc)]
        else:
            for c, r in zip(pc, rc):
                disc = (c.hits, c.label, c.area, bool(getattr(c, "measured", False)), None if getattr(c, "seethru", None) is None else bool(c.seethru))
                if disc != (r[4], r[6], r[7], r[9], r[10]):
                    diff.setdefault("cands", []).append({"py": list(disc), "rs": [r[4], r[6], r[7], r[9], r[10]]})
                    break
                fdev("cand_uv", [c.u, c.v], r[:2]); fdev("cand_flow", c.flow, r[2:4]); fdev("cand_travel", c.travel, r[5]); fdev("cand_light", c.light, r[8])
        row = {"f": self.frame_no, "net": net is not None, "state": obs.state, "diff": diff, "dev": dev, "rs_ms": rs_ms, "py_ms": py_ms}
        if diff and self.first is None:
            self.first = self.frame_no
        self.log.write(json.dumps(row) + "\n")
        self.log.flush()
        return obs


NT.NetTracker = DualTracker

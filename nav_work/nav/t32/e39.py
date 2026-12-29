"""t32/e39.py: baseline 039 (vision-sim MotionTracker, v2 path of track_sim.run without the MuJoCo world) driven by recorded frames.
Inputs per frame: rgb (640x360 upright), rel/stp (X_new = rel X_old + stp, cv2 camera axes), floor normal (camera, pointing down), height.
Differences from track_sim v2 (no world here): no fovea (sharp 2x frame), no ToF belief clues, no gaze (detectalways), sensors' declared
step covariance = constant diag (ROT_SD deg, POS_SD m per frame). NET39 = surface (039's SurfaceNet single_w32) | be7f (Be7f p(moving) as
object map, light = Be7f light) | none."""
import os, sys
os.environ.setdefault('TRACKER_FLAGS', 'chroma,follow,stophold,seethrough,switch2,pieces2,layers,precise,regionpaths,detectalways,waitbest,lightodds,still1px,trailedge,fastest')
os.environ.setdefault('STILL_PX', '1')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2
from background import BackgroundLayer
from ego_motion import EgoMotion
from flow_parsing import FlowParsing
from tracker import MotionTracker, FLAGS

GYRO_NOISE = np.radians(0.5); JOINT_POSITION_NOISE = 0.002


def make_nanotrack():
    import track_sim
    return track_sim.make_nanotrack()


_SN = {}
def surface_net():
    if 'n' not in _SN:
        import torch; torch.set_num_threads(int(os.environ.get('E39_THREADS', '1')))
        from scene_tracker import SurfaceNet
        _SN['n'] = SurfaceNet()
    return _SN['n']


class E39:
    def __init__(self, K, fps=15.0, net='surface', rot_sd_deg=0.5, pos_sd=0.003, nano=True):
        self.K = np.asarray(K, float); self.net = net
        self.tr = MotionTracker(self.K, object_map_includes_still=True, use_edge_regions=os.environ.get('E39_EDGE', '1') == '1')
        self.flow = FlowParsing(self.K, GYRO_NOISE * np.sqrt(1.0 / fps), JOINT_POSITION_NOISE)
        self.ego = EgoMotion(self.K)
        self.layer = BackgroundLayer(self.K)
        self.tr.motion_marks = self.layer.marks
        if nano: self.tr.make_follower = make_nanotrack
        r = np.radians(rot_sd_deg); self.cov = np.diag([r * r] * 3 + [pos_sd ** 2] * 3)
        self.floor = None; self.n = 0
        self.ext = None   # external net output for this frame (be7f): (object_map full-size float, light full-size float, floor or None)

    def step(self, rgb, rel, stp, normal, height):
        tr, flow = self.tr, self.flow
        if self.floor is None: self.floor = (np.asarray(normal, float), float(height))
        fn, fh = self.floor
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        box = (tr.u, tr.v, tr.half * 1.5 + 8) if tr.tracking else None
        self.ego.update(gray, rel, stp, box)
        om = lm = fl = None
        if self.net == 'surface':
            sn = surface_net(); om = sn.objects(rgb); lm = sn.last_light; fl = sn.last_floor
        elif self.net == 'be7f' and self.ext is not None:
            om, lm, fl = self.ext
        tpx = None
        if tr.tracking and tr.object_mask is not None:
            tpx = cv2.dilate(tr.object_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        flow.prior_cov = self.cov
        flow.update(gray, rel, stp, normal, height, fl, tpx)
        tr.camera_t = flow.t; tr.H_rot = flow.H_step; tr.map_cov_fn = flow.map_cov
        tr.camera_step = (flow.R, flow.t, flow.cov, flow.floor_used); tr.floor_map = fl
        self.layer.update(gray, rel, stp, fn, fh)
        self.floor = (np.asarray(normal, float), float(height))
        obs = tr.update(rgb, rel, detect=True, H=flow.H_floor, blobs=None, up=(-np.asarray(normal))[:2], object_map=om, light_map=lm, fovea=None)
        self.n += 1
        return obs


def be7f_cache(tag, cd='/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/cache_real'):
    """{frame i: (mask uint8 90x160 raw Be7f before the F1 gate, light float on the mask)} from the h2 replay's net cache."""
    import glob
    out = {}
    for f in sorted(glob.glob(f'{cd}/{tag}.c*.npz')):
        z = np.load(f); n = int(z['n'])
        for j in range(n):
            sh = tuple(z[f'shape_{j}']); m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(np.uint8)
            lt = np.zeros(sh, np.float32); lt[m > 0] = z[f'lv_{j}'].astype(np.float32) / 255.0
            out[int(z[f'i_{j}'])] = (m, lt)
    return out


def be7f_maps(entry, shape=(640, 360)):
    m, lt = entry
    om = cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    lm = cv2.resize(lt, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return om, lm, None

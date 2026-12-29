"""t53p/eval53.py (copy of t53c/eval53.py, T53p switches). t49/eval51.py: frozen T49 evaluation (copy of t47/eval47.py; T48 switches FROZEN below). `run K SET` (SET tune|held). `run K` (worker K of 2): chunks = merged case windows +-2 s context, seg47.run per chunk with a
temporary F cache (deleted after the chunk), result out/eval47/*.pkl (resumable). `post`: table res/eval47.md + worst-case PNGs."""
import sys, os, json, pickle, time, shutil, collections, traceback
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53p'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, ref51 as R9, core51 as C, seg53 as SG, con53 as K
N = M.N; D = f'{N}/t53p'; OUT = f'{D}/out/eval53'; TAGS = ['t42v_l_s217', 't42v_l_s218', 't42v_l_s233']
SETS = dict(tune=['t42v_l_s217', 't42v_l_s218'], held=['t42v_l_s233'])
# FROZEN T49 detector switches (chosen on the tune dev set only); base = T48 frozen
FROZEN = dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=2, BORDER=1, SIZEK=0.07, OWN=2, JIT=8.0, ZSH=3, ZSHM=6, CARRYZ=1, INT=1, LRING=1, RRMAX=10.5, PKT=1), CX=dict(CHAIN=3), PS=dict(OKN=0, STOPF=1, LINKGAP2=8, BANC=1, LDIR=1, OWNSEG=1, ANCH=1))   # T50 FROZEN 2026-12-19 = dev V3 (T49 W2 + leak fix + INT + LRING + RRMAX + rule-c ban + LDIR)
def apply(Fz):
    R8.X.update(Fz['X']); R9.X9.update(Fz['X9']); C.CX.update(Fz['CX']); SG.PS.update(Fz['PS'])
apply(FROZEN); C.SCACHE = None
SG.PS.update(FROZEN['PS'])   # seg53 is a separate module: same T51 PS
# t53 FROZEN additions (set after the dev iteration): seg53.PS3 + con53.CP overrides
FROZEN53 = dict(PS3=dict(CONTRA=1, TRIM=1, CSTOP=1, OWNX=1, CEXT=0, CEAR=(0.4, 2.5), CECI=0.2, CEN=4, OWNE=1, ZPRUNE=1), CP=dict())   # T53p = T53n (CEXT=0) + own-evidence seed rule (OWNE) + zone pruning (ZPRUNE), design 055 §99   # = seg53 defaults after dev iteration 1 (2026-12-21)
SG.PS3.update(FROZEN53['PS3']); K.CP.update(FROZEN53['CP'])
# user rule (a) 2026-12-19: truth target yaw rate (deg/s) from the mover log pose45 reads; moving = translation > 0.1 m/s OR |yaw| > 15 deg/s
YAWMV = 15.0
def yawrate(tag, T):
    import render44 as R4
    mt, mx, my, myaw = R4.mover_track(tag); y = lambda t: np.interp(t, mt, myaw)
    return np.degrees((y(T + 0.1) - y(T - 0.1)) / 0.2)
_ci = M.Clip.__init__
def _ci2(self, tag, *a, **k):
    _ci(self, tag, *a, **k); self.Z = dict(self.Z); self.Z['yawr'] = yawrate(tag, self.T)
if not getattr(M.Clip, '_yaw50', False): M.Clip.__init__ = _ci2; M.Clip._yaw50 = True
def spin_only(Z, f): return bool(Z['tspeed'][f] <= 0.1 and abs(Z['yawr'][f]) > YAWMV)
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)


def still_wrong(Z, T, f, after=3.0, before=3):
    """user rule 5 (2026-12-19): a flag on a still target (speed < 0.05) is WRONG only if the target has not started yet (its next
    moving frame is more than `before` frames away) or never moved; a flag within `after` s after the target's last moving frame is OK"""
    sp = Z['tspeed']; mv = (sp > 0.1) | (np.abs(Z['yawr']) > YAWMV) if 'yawr' in Z else sp > 0.1
    if mv[f]: return False   # user rule (a): spinning in place counts as moving -> a flag is right
    g = f - 1
    while g >= 0 and T[g] >= T[f] - after:
        if mv[g]: return False
        g -= 1
    if any(mv[f + 1:f + before + 1]): return False
    return True


def cases_of(tag):
    return json.load(open(f'{N}/diag45/out/{tag}.cases45.json'))['cases']


def windows(tag, T, c, W):
    i0 = c['i0']; i1 = int(np.searchsorted(T, T[i0] + W + 1e-6))
    if c['kind'] == 'fix' and W == 0.5: i1 = max(i1, c['i1'])
    return i0, i1


def chunks(tag, T):
    iv = []
    for c in cases_of(tag):
        i0 = c['i0']; i1 = int(np.searchsorted(T, T[i0] + 1.0 + 1e-6))
        if c['kind'] == 'fix': i1 = max(i1, c['i1'])
        iv.append((int(np.searchsorted(T, T[i0] - 2.0)), min(len(T) - 1, int(np.searchsorted(T, T[i1] + 2.0)))))
    iv.sort(); m = []
    for a, b in iv:
        if m and a <= m[-1][1] + 1: m[-1][1] = max(m[-1][1], b)
        else: m.append([a, b])
    return m


def pk(m): return np.packbits(m)


def run(K, tags):
    os.makedirs(OUT, exist_ok=True)
    L = []
    for tag in tags:
        T = np.load(f'{N}/diag45/out/{tag}.pose45.npz')['sim_t']
        for a, b in chunks(tag, T): L.append((tag, a, b))
    L.sort(key=lambda x: -(x[2] - x[1]))
    mine = [x for i, x in enumerate(L) if i % 2 == K]
    clips = {}
    for tag, a, b in mine:
        fn = f'{OUT}/{tag}_{a}_{b}.pkl'
        if os.path.exists(fn): continue
        if tag not in clips: clips[tag] = M.Clip(tag)
        clip = clips[tag]; cd = f'{D}/dev/evc{K}'; shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
        t0 = time.time(); logs = []
        try:
            res, B = SG.run(clip, list(range(a, b + 1)), cd, log=lambda s: logs.append(s), store=True)
            ms = 1000 * (time.time() - t0) / (b - a + 1)
            fr = {}
            for f in range(a, b + 1):
                fr[f] = [(oi, pk(o['track'][f])) for oi, o in res.items() if f in o['track'] and o['start'] <= f <= o['end']]
            objs = {oi: dict(start=o['start'], end=o['end'], seeds=o['seeds'], t_on=o['t_on']) for oi, o in res.items()}
            pickle.dump(dict(tag=tag, a=a, b=b, ms=ms, frames=fr, objs=objs, logs=logs), open(fn + '.tmp', 'wb')); os.replace(fn + '.tmp', fn)
            print(f'chunk {tag} {a}-{b} frames {b - a + 1} objects {len(objs)} ms/frame {ms:.0f}', flush=True)
        except Exception:
            print('CHUNK FAIL', tag, a, b, traceback.format_exc()[-600:], flush=True)
            open(f'{OUT}/{tag}_{a}_{b}.fail', 'w').write(traceback.format_exc())
        shutil.rmtree(cd, ignore_errors=True)
    print('WORKER DONE', K, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(int(sys.argv[2]), SETS[sys.argv[3]])
    else:
        import post53; post53.main(sys.argv[2])

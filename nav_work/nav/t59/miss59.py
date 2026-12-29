"""t59/miss59.py NAME TAG [TAG ...]: moving truth segments (per-frame rules of t58/prb58: moving = truth >= 40 px and > 0.1 m/s, runs with
gaps <= 3, >= 3 frames, on all chunk frames as t58/miss58) that T47 found (>= 1 hit) but NEW misses entirely -> every frame drawn original |
result (NEW) into draw/NAME_NEW/missed/, list res/sets/missed_NAME_NEW.txt. Also the reverse count (found by NEW, missed by T47)."""
import sys, os, glob, pickle
import sc59
import numpy as np, cv2
import ref46 as M, ref47 as Q, clip51 as CL, render44 as R4, lk51 as LK, truth59 as TRU
name, tags = sys.argv[1], sys.argv[2:]
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def load(cdir, tag):
    FR = {}
    for fn in sorted(glob.glob(f'{cdir}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f in range(c['a'], c['b'] + 1): FR[f] = []
        for f, v in c['frames'].items(): FR[f] = [unpack(p) for oi, p in v]
    return FR
def per_frame(clip, S, FR, frames, TR):
    Z = clip.Z; out = {}
    for f in frames:
        if CL.clipped(clip.tag, f) or f not in FR or not S['pok'][f]: continue
        if f not in TR: TR[f] = LK.truth_half(S, Z, f, R4)
        tmh = TR[f]; d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
        sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); hit = False
        for m in FR[f]:
            ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
            if i16 < 0.1 * ar: continue
            if (i8 >= 0.3 * ar or i8 >= 75) and npx >= 40: hit = True
        out[f] = dict(mov=npx >= 40 and sp > 0.1, hit=hit)
    return out
def segs(R):
    fs = sorted(f for f, r in R.items() if r['mov']); out = []; cur = []
    for f in fs:
        if cur and f - cur[-1] > 3: out.append(cur); cur = []
        cur.append(f)
    if cur: out.append(cur)
    return [s for s in out if len(s) >= 3]
od = f'{sc59.D}/draw/{name}_NEW/missed'; os.makedirs(od, exist_ok=True); L = []; nseg = 0; rev = 0; nall = 0
for tag in tags:
    cd_ = os.environ.get('CDIR', name); FA = load(f'{sc59.D}/out/sets/{cd_}/T47', tag); FB = load(f'{sc59.D}/out/sets/{cd_}/NEW', tag); fr = sorted(FB)
    clip = M.Clip(tag); S = TRU.seg(tag); TR = {}
    A = per_frame(clip, S, FA, fr, TR); B = per_frame(clip, S, FB, fr, TR)
    for sg in segs(A):
        nall += 1; ha = any(A[f]['hit'] for f in sg); hb = any(B.get(f, {}).get('hit') for f in sg)
        if hb and not ha: rev += 1
        if ha and not hb:
            nseg += 1; L.append(f'# {tag} segment {sg[0]}-{sg[-1]} ({len(sg)} moving frames): T47 hits {sum(A[f]["hit"] for f in sg)}, NEW 0')
            for f in sg:
                tmh = TR[f]; bl = LK.leak_blobs(FB[f], tmh)
                pan = LK.draw_panel(clip.img(f), FB[f], tmh, [f'NEW {tag[-22:]} f{f}', 'NEWLY MISSED vs T47', f'speed {clip.Z["tspeed"][f]:.2f}'], bl)
                p = f'{od}/missed_{tag}_{f}.jpg'; cv2.imwrite(p, pan, [cv2.IMWRITE_JPEG_QUALITY, 80]); L.append(p)
os.makedirs(f'{sc59.D}/res/sets', exist_ok=True)
open(f'{sc59.D}/res/sets/missed_{name}_NEW.txt', 'w').write(f'# {name} NEW: {nseg} segments newly missed vs T47 (of {nall} moving segments; found by NEW but missed by T47: {rev})\n' + '\n'.join(L) + '\n')
print(name, 'newly missed segments', nseg, 'of', nall, 'reverse', rev)

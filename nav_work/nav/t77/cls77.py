"""t76/cls76.py CHANGED_LIST VB_NAME VB_DIR OUTJSON DRAWDIR [NDRAW]: exact classification of the NEW wrong regions of a candidate vs T72
(design 055 §126, step 1). For every frame of CHANGED_LIST where the candidate has false2 or spill2 and T72 does not, each wrong blob of the
candidate (lk51.leak_blobs: detected px outside truth + 3 px, >= 30 half px) that is new (< 50 % covered by T72's detections) is classified with
the sim's own truth layers:
  evalset domains (seq / held / real: vision-sim npz with clean, no_target, no_shadow, no_reflection):
     own light  = |clean - no_target| > LD outside the mover bodies (seg_type 5)  (what changes when the movers are taken away)
     own shadow = own light & |clean - no_shadow| > LD;   own reflection = own light & |clean - no_reflection| > LD
     static shadow / reflection (diagnostic) = (|clean - no_shadow| or |clean - no_reflection|) > LD and not own light
  photo domains (pho / phg: datagen label = class | own-light bit 8; no split layers): own light = bit 8; split by luminance against the
     surrounding same-class px without the light bit: darker (ratio < 0.85) = own shadow, else own reflection.
  class: (a) own shadow if >= 30 % of the blob lies on own shadow (dilated 2 px) and shadow >= reflection; (b) own reflection likewise;
         (c) spill if it touches the mover's near zone (max(16, 0.5 truth bbox)) and is neither; (d) false otherwise (static shadows /
         reflections included; tagged).
Frame class = the worst class of its new blobs (d > c > a, b). Lost hits (T72 hit, candidate not): cause from object ids / on-truth px."""
import sys, os, glob, pickle, json, collections, random
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); import common61b as C
sys.path.insert(0, f'{N}/t59'); import truth59 as TR
import lk51 as LK, render44 as R4
import numpy as np, cv2
H, W = C.H, C.W; LD = 2.5; SIMD = '/Users/samsung-pc/MicroduckLab/vision-sim/data'
DOMDIR = dict(seq='seq039bTF', hld='held039bTF', rea='spd_realU', pho='photo_test', phg='photo_test')
LST, VB, VBD, OJ, DD = sys.argv[1:6]; ND = int(sys.argv[6]) if len(sys.argv) > 6 else 6
T72F = os.environ.get('BASEF', f'{N}/t72/out/final_T72')


def frames(root, st, tag):
    FR = {}
    for fn in sorted(glob.glob(f'{root}/{st}/{tag}_*.pkl')): FR.update(pickle.load(open(fn, 'rb'))['frames'])
    return FR


class Truth:
    def __init__(self, tag):
        code = tag[4:7]; nm = tag[8:]; self.photo = code in ('pho', 'phg')
        self.z = np.load(f'{SIMD}/{DOMDIR[code]}/{nm}.npz', mmap_mode=None, allow_pickle=True); self.tag = tag
        self.S = TR.seg(tag); self.clip = C.clip_of('sim', tag); self.cache = {}; self.A = {}

    def a(self, k):
        if k not in self.A: self.A[k] = self.z[k]
        return self.A[k]

    def layers(self, f):
        if f in self.cache: return self.cache[f]
        hz = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.3
        if self.photo:
            lab = self.a('label')[f]; own = (lab & 8) > 0; cls = lab & 7; body = cls == 1
            L = cv2.cvtColor(self.a('rgb')[f], cv2.COLOR_RGB2LAB)[..., 0].astype(float)
            sh = np.zeros_like(own); rf = np.zeros_like(own)
            n, cc = cv2.connectedComponents(own.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                m = cc == i; ring = (cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~own & ~body
                if ring.sum() < 5: continue
                (sh if L[m].mean() < 0.85 * L[ring].mean() else rf)[m] = True
            self.gid = cls.astype(np.int16)
            out = dict(own=own, sh=sh, rf=rf, ssh=np.zeros_like(own), srf=np.zeros_like(own), body=body)
        else:
            cl = self.a('clean')[f].astype(np.int16); d = lambda k: np.abs(cl - self.a(k)[f].astype(np.int16)).max(-1) > LD
            lum = lambda a: a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            body = (self.a('seg_type')[f] == 5) & (self.a('seg_id')[f] == int(self.z['target_geom'])); dt, dr = d('no_target'), d('no_reflection')
            own = dt & ~body; dl = lum(self.a('clean')[f]) - lum(self.a('no_target')[f])
            # no_shadow re-shades the whole scene, so it cannot isolate shadows: own shadow = own px made darker by the mover; own reflection =
            # own px that also change without reflections and are not darkened; static shadow = clean darker than no_shadow beyond the
            # scene-wide re-shading (median + 4)
            sh = own & (dl < -LD); rf = own & dr & ~sh
            dsl = lum(self.a('no_shadow')[f]) - lum(self.a('clean')[f]); ssh = (dsl > np.median(dsl) + 4.0) & ~dt & ~body
            self.gid = cv2.resize(np.where(self.a('seg_type')[f] == 5, self.a('seg_id')[f], -1).astype(np.int16), (W, H), interpolation=cv2.INTER_NEAREST)
            out = {k: hz(v) for k, v in dict(own=own, sh=sh, rf=rf, ssh=ssh, srf=dr & ~dt & ~body, body=body).items()}
        self.cache[f] = out; return out

    def truth(self, f): return LK.truth_half(self.S, self.clip.Z, f, R4)


def classify(blob, L, near):
    k5 = np.ones((5, 5), np.uint8); a = blob.sum()
    fs = (blob & (cv2.dilate(L['sh'].astype(np.uint8), k5) > 0)).sum() / a; fr = (blob & (cv2.dilate(L['rf'].astype(np.uint8), k5) > 0)).sum() / a
    fss = (blob & L['ssh']).sum() / a; fsr = (blob & L['srf']).sum() / a; fb = (blob & L['body']).sum() / a
    if max(fs, fr) >= 0.3: c = 'a' if fs >= fr else 'b'
    elif (blob & near).any(): c = 'c'
    else: c = 'd'
    sub = ''
    if c in 'cd': sub = 'static_shadow' if fss >= 0.3 and fss >= fsr else 'static_reflection' if fsr >= 0.3 else 'mover_body_outside_truth' if fb >= 0.3 else 'plain'
    return c, dict(fs=round(float(fs), 2), fr=round(float(fr), 2), fss=round(float(fss), 2), fsr=round(float(fsr), 2), fb=round(float(fb), 2), sub=sub)


def panel(img, regs, t, title, extra=None):
    S = 2; x = cv2.resize(img, (W * S, H * S), interpolation=cv2.INTER_NEAREST)
    def ol(m, col, th=2):
        cs, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(x, cs, -1, col, th)
    if t is not None: ol(t, (0, 255, 0))
    for m in regs: ol(m, (255, 0, 255))
    if extra is not None:
        for m, col in extra: ol(m, col, 2)
    return x


def main():
    rows = [l.split() for l in open(LST) if l.strip()]
    LOSTS = set(tuple(x) for x in json.load(open(os.environ['LOSTJ']))['lost']['twin_sim_lost']) if os.environ.get('LOSTJ') else None
    if LOSTS:
        have = set((a, b, int(c)) for a, b, c, _, _ in rows)
        rows += [[a, b, str(c), 'T72:hit', 'X:nohit'] for a, b, c in sorted(LOSTS - have)]
        rows.sort(key=lambda r: (r[1], int(r[2])))
    TRU = {}; OUT = dict(new_blobs=[], frames=[], lost=[]); FRC = {}
    for st, tag, f, a, b in rows:
        if st != 'sim': continue
        f = int(f); A = set(a.split(':')[1].split('+')); B = set(b.split(':')[1].split('+'))
        newerr = bool(({'false2', 'spill2'} & B) - A); lost = ('hit' in A and 'hit' not in B) if LOSTS is None else (st, tag, f) in LOSTS
        if not newerr and not lost: continue
        if tag not in TRU: TRU.clear(); TRU[tag] = Truth(tag)
        T = TRU[tag]
        if (VB, tag) not in FRC: FRC.clear(); FRC[(VB, tag)] = frames(VBD, st, tag); FRC[('T72', tag)] = frames(T72F, st, tag)
        rb = [(o, C.up(p)) for o, p in FRC[(VB, tag)].get(f, [])]; ra = [(o, C.up(p)) for o, p in FRC[('T72', tag)].get(f, [])]
        t = T.truth(f)
        if lost:
            on = lambda m: int((m & t).sum())
            ha = sorted([(on(m), o) for o, m in ra], reverse=True)[:2]; hb = sorted([(on(m), o) for o, m in rb], reverse=True)[:2]
            ida = ha[0][1] if ha and ha[0][0] > 0 else None; idb = hb[0][1] if hb and hb[0][0] > 0 else None
            prop_b = [o for o, m in rb if 60000 <= o % 100000 < 70000]
            if not rb or idb is None: cause = 'no region on the mover (hold ended / object dropped)'
            elif ida is not None and ida % 100000 == idb % 100000: cause = 'same object, smaller or shifted outline (hit test failed)'
            elif idb % 100000 >= 60000 and idb % 100000 < 70000: cause = 'proposal object replaced the T72 object (dedupe / hold chain)'
            else: cause = 'other object id on the mover (hold chain changed)'
            OUT['lost'].append(dict(tag=tag, f=f, T72=ha, VB=hb, props=prop_b, cause=cause, truth_px=int(t.sum())))
        if not newerr: continue
        L = T.layers(f); ys, xs = np.nonzero(t)
        if len(ys):
            r = max(16, int(0.5 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
            near = cv2.dilate(t.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        else: near = np.zeros((H, W), bool)
        det72 = np.zeros((H, W), bool)
        for _, m in ra: det72 |= m
        bl = LK.leak_blobs([m for _, m in rb], t); cl = []
        for ar, cx, cy, m in bl:
            if (m & det72).sum() >= 0.5 * m.sum(): continue
            c, info = classify(m, L, near); gg, gc = np.unique(T.gid[m], return_counts=True); info['geom'] = int(gg[gc.argmax()]); info['geom_frac'] = round(float(gc.max() / gc.sum()), 2); oid = [o for o, mm in rb if (mm & m).any()]
            cl.append((c, m)); OUT['new_blobs'].append(dict(tag=tag, f=f, area=int(ar), c=c, ids=oid, **info))
        order = 'abcd'; wc = max([c for c, _ in cl], key=order.index) if cl else 'none'
        OUT['frames'].append(dict(tag=tag, f=f, cls=wc, kinds=sorted(B - A), blobs=[c for c, _ in cl]))
        FRC.setdefault('_draw', []).append((tag, f, wc))
        # store blobs for drawing (only masks of a sample later)
        OUT.setdefault('_m', {})[(tag, f)] = [(c, np.packbits(m.ravel())) for c, m in cl]
    cnt = collections.Counter(r['cls'] for r in OUT['frames']); bc = collections.Counter(r['c'] for r in OUT['new_blobs'])
    sub = collections.Counter((r['c'], r['sub']) for r in OUT['new_blobs']); pt = collections.Counter((r['tag'], r['cls']) for r in OUT['frames'])
    lc = collections.Counter(r['cause'] for r in OUT['lost'])
    summ = dict(frames=len(OUT['frames']), frame_cls=dict(cnt), blob_cls=dict(bc), blob_sub={f'{a}:{b}': v for (a, b), v in sub.items()},
                per_tag={f'{a}:{b}': v for (a, b), v in sorted(pt.items())}, lost=len(OUT['lost']), lost_cause=dict(lc))
    # draw a sample per class (original + truth green + own shadow blue + own reflection cyan | T72 | candidate with the blob yellow)
    rng = random.Random(76); col = {'a': (255, 128, 0), 'b': (255, 255, 0), 'c': (0, 165, 255), 'd': (0, 0, 255)}
    for c in 'abcd':
        fr = [r for r in OUT['frames'] if r['cls'] == c]
        for r in rng.sample(fr, min(ND, len(fr))):
            tag, f = r['tag'], r['f']; T = Truth(tag); L = T.layers(f); t = T.truth(f); img = T.clip.img(f)
            ra = [C.up(p) for o, p in frames(T72F, 'sim', tag).get(f, [])]; rb = [C.up(p) for o, p in frames(VBD, 'sim', tag).get(f, [])]
            bm = [(np.unpackbits(p)[:H * W].reshape(H, W).astype(bool), col[cc]) for cc, p in OUT['_m'][(tag, f)]]
            im = np.hstack([panel(img, [], t, '', [(L['sh'], (255, 0, 0)), (L['rf'], (255, 255, 0))]), panel(img, ra, t, ''), panel(img, rb, t, '', bm)])
            bar = np.zeros((44, im.shape[1], 3), np.uint8)
            cv2.putText(bar, f'{tag} g{f} class ({c})  new blobs {"".join(r["blobs"])}', (6, 16), 0, 0.45, (255, 255, 255), 1)
            cv2.putText(bar, f'original: truth green, own shadow blue, own refl cyan | T72 magenta | {VB} magenta, new blob a=orange b=cyan c=amber d=red', (6, 36), 0, 0.38, (255, 255, 255), 1)
            os.makedirs(f'{DD}/{c}', exist_ok=True); cv2.imwrite(f'{DD}/{c}/{tag}_{f}.jpg', np.vstack([bar, im]))
    OUT.pop('_m', None); OUT['summary'] = summ
    json.dump(OUT, open(OJ, 'w'), default=str); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()

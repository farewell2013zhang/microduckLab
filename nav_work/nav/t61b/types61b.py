"""t61b/types61b.py KIND SET BEFORE_JSON AFTER_JSON PFDIR T61COMBO PFCOMBO DRAWDIR: false-type counts F1-F5 before (T61 variant) / after (T61b
variant) + before/after drawings with the rejection reason. Type of a false S3 / S4 region = the post-filter's verdict on that object
(nearest judged frame): out of view -> F1; pose error -> F2 if the region is a thin band (T61 sliver geometry) else F1; parallax
disocclusion -> F3; light change -> F5 if darkening (median gain < 1: shadow / shading edge) else F4 (highlight / brightening);
view dependent (S4 hold ended while the camera moved) -> F4; kept -> remaining. Frames are counted once per type. Main-object false frames
(S1 / S2 / stage-1 seeds, untouched by T61b) are counted separately. KIND t59 (twin / sim; JSONs = dsc61b output with fobj)."""
import sys, os, json, glob, pickle, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61b')
import common61b as C
import numpy as np, cv2
kind, st, bj, aj, pf, c61, cb, dd = sys.argv[1:9]
NMAX = int(os.environ.get('NMAX', 6))
J = collections.defaultdict(list)
for fn in glob.glob(f'{pf}/judge_*.jsonl'):
    for l in open(fn): j = json.loads(l); J[(j['tag'], j['obj'])].append(j)
def ftype(j):
    if j is None: return 'unjudged'
    w = j['why']; i = j['info']
    if w.startswith('out of view'): return 'F1_out_of_view'
    if w.startswith('pose error'): return 'F2_pose_thin_band' if i.get('thin') else 'F1_pose_blob'
    if w.startswith('parallax'): return 'F3_disocclusion'
    if w.startswith('light'): return 'F5_darkening_shadow' if i.get('gmed', 1) < 1 else 'F4_brightening_highlight'
    if w.startswith('view dep'): return 'F4_view_dependent'
    return 'remaining'
def jnear(tag, o, f):
    js = J.get((tag, o), []); return min(js, key=lambda q: abs(q['f'] - f)) if js else None
B = json.load(open(bj)); A = json.load(open(aj))
def count(D, tagset=None):
    per = collections.defaultdict(set); ex = collections.defaultdict(list)
    for tag, f, oid, f2 in D['fobj']:
        if tagset and tag not in tagset: continue
        if oid < 10000: per['main_object'].add((tag, f)); continue
        t = ftype(jnear(tag, oid - 10000, f)); per[t].add((tag, f)); ex[t].append((tag, f, oid))
    return {k: len(v) for k, v in sorted(per.items())}, ex
cb_, exb = count(B); ca_, exa = count(A)
out = dict(before=cb_, after=ca_, before_total=B['newc']['false'], after_total=A['newc']['false'])
print(json.dumps(out))
if dd != '-':
    import lk51 as LK
    sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR; TR.patch(C.M); SEG = {}
    os.makedirs(dd, exist_ok=True)
    def regs_at(cdir, tag, f):
        for fn in sorted(glob.glob(f'{cdir}/{tag}_*.pkl')):
            c = pickle.load(open(fn, 'rb'))
            if c['a'] <= f <= c['b']: return [(oi, C.up(p)) for oi, p in c['frames'].get(f, [])]
        return []
    for t, L in exb.items():
        if t == 'remaining': continue
        seen = set(); n = 0
        for tag, f, oid in L:
            if (tag, oid) in seen or n >= NMAX: continue
            seen.add((tag, oid)); n += 1
            clip = C.clip_of(st, tag); j = jnear(tag, oid - 10000, f)
            rb = regs_at(c61, tag, f); ra = regs_at(cb, tag, f)
            if tag not in SEG: SEG[tag] = TR.seg(tag)
            tm = LK.truth_half(SEG[tag], clip.Z, f, C.R4)
            inf = {k: v for k, v in j['info'].items() if k not in ('rr',)}
            p1 = LK.draw_panel(clip.img(f), [m for oi, m in rb], tm, [f'T61 {tag[-12:]} f{f}', f'false {t}', f'obj {oid - 10000} {j["src"]}'])
            p2 = LK.draw_panel(clip.img(f), [m for oi, m in ra], tm, ['T61b (after)', f'rejected: {j["why"][:34]}', str(inf)[:44], str(inf)[44:88], str(inf)[88:132]])
            cv2.imwrite(f'{dd}/{t}_{tag}_{f}_o{oid - 10000}.jpg', np.hstack([p1, np.full((640, 6, 3), 255, np.uint8), p2[:, 364:]]), [cv2.IMWRITE_JPEG_QUALITY, 80])

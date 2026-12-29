"""t62/diag/dbgdraw.py STAGEJSON SET STAGEPREFIX N OUTDIR: draw N frames of a stage (bodies hitting = magenta, W2b con px = cyan, truth green)"""
import sys, json, pickle, zlib, glob, numpy as np, cv2, re
sys.path[:0] = ['/Users/samsung-pc/MicroduckLab/nav_work/nav/' + p for p in ('t58', 't53/e51', 'seg44', 't59', 't62')]
import common61b as CB, draw61d as DR, lk51 as LK, render44 as R4
H, W = 320, 180
def uz(b): return np.unpackbits(np.frombuffer(zlib.decompress(b), np.uint8))[:H * W].reshape(H, W).astype(bool)
S = json.load(open(sys.argv[1])); st = sys.argv[2]; pre = sys.argv[3]; n = int(sys.argv[4]); od = sys.argv[5]
import os; os.makedirs(od, exist_ok=True)
ks = sorted(k for k, v in S.items() if v.startswith(pre)); ks = [ks[int(i)] for i in np.linspace(0, len(ks) - 1, min(n, len(ks)))] if ks else []
STN = dict(tw='fresh59', simdev='sim', dP='dP', dY='dY')
for k in ks:
    s, tag, f, a = k.split('|'); f = int(f)
    dd = glob.glob(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t62/out/sets/dump_{s}/*/dump_{tag}_*.pkl')
    for fn in dd:
        A = pickle.load(open(fn, 'rb'))
        if f in A['dump']: d = A['dump'][f]; L = pickle.load(open(fn.replace('/dump_' + tag, '/' + tag), 'rb'))['logs']; break
    clip = CB.clip_of(STN[s], tag)
    if s == 'dY':
        cl = cv2.imread(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t60/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED); tm = cv2.resize((cl == 10 + int(a)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    else:
        import truth58, truth59; TR = truth58 if s == 'dP' else truth59; Sg = TR.seg(tag); tm = LK.truth_half(Sg, dict(npx=Sg['npx']), f, R4)
    bm = [uz(b['body']) for b in d['bodies']]; con = uz(d['con']) if 'con' in d else np.zeros((H, W), bool)
    ys, xs = np.nonzero(tm); near = [i for i, m in enumerate(bm) if (m & (cv2.dilate(tm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)).sum() >= 0.3 * m.sum()]
    vl = [l.split(': ', 1)[1][:60] for l in L if re.match(rf'contra veto {f}/(\d+) ', l) and int(re.match(rf'contra veto {f}/(\d+) ', l).group(1)) in near]
    tests = [('S' if bm and d['bodies'][i]['strict'] else 'n') for i in near]
    pan = DR.panel(clip.img(f), [bm[i] for i in near], tm, [f'{s} {tag} f{f}: {S[k]}', f'bodies {tests}', (vl[0] if vl else '')[:62], 'cyan = W2b contradiction px'], [(0, 0, 0, con)])
    cv2.imwrite(f'{od}/{pre.replace(" ", "_")[:12]}_{tag}_{f}.jpg', pan, [cv2.IMWRITE_JPEG_QUALITY, 80])
print(len(ks))

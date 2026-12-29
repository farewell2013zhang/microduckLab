"""t61c/lost61c.py: which yard animal visits were found by T61 C12_S3 but lost by T61b C12_S3+pf, and which pf61b test rejected the
S3 frames that had hit the animal. Prints one line per rejected hit frame and draws original | T61 hit (+ judge reason) into
draw/lost_yard61/. Usage: lost61c.py"""
import sys, os, json, glob, pickle, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t61c'
sys.path.insert(0, D); sys.path.insert(0, f'{N}/t60')
import common61b as C
import numpy as np, cv2
from draw60 import unpack, half, dil, panel
TD = f'{N}/t61'; K9 = np.ones((9, 9), np.uint8); K7 = np.ones((7, 7), np.uint8)
a = json.load(open(f'{N}/t61/res/sets/score61_yard61_C12_S3.json')); b = json.load(open(f'{N}/t61b/res/sets/score61_yard61_C12_S3_pf.json'))
bv = {(v['tag'], v['k']): v['found'] for v in b['visit_rows']}
lost = [v for v in a['visit_rows'] if v['found'] and not bv[(v['tag'], v['k'])]]
OUTD = f'{D}/draw/lost_yard61'; os.makedirs(OUTD, exist_ok=True)
summ = collections.Counter(); rows = []
for v in lost:
    tag, k = v['tag'], v['k']
    J = {}
    for l in open(f'{N}/t61b/out/pf/final/yard61/judge_{tag}.jsonl'):
        j = json.loads(l); J[(j['obj'], j['f'])] = j
    clip = C.clip_of('yard61', tag)
    FR = {}
    for fn in sorted(glob.glob(f'{N}/t61/out/sets/yard61/C12_S3/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, vv in c['frames'].items():
            if v['f0'] <= f <= v['f1']: FR[f] = vv
    for f in sorted(FR):
        cl = cv2.imread(f'{TD}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
        mk = half(cl == 10 + k)
        if mk.sum() == 0: continue
        dk = dil(mk, K9)
        for oi, p in FR[f]:
            m = unpack(p); ov = (m & dk).sum()
            if not (ov >= 0.3 * m.sum() or ov >= 75): continue
            if oi < 10000: why = 'main object'; inf = {}
            else:
                j = J.get((oi - 10000, f)); why = j['why'] if j else 'not judged (gap fill / edge)'; inf = j['info'] if j else {}
                if j and j['keep']: why = 'kept frame, object dropped (object rule)'
            summ[why] += 1
            ln = f'{tag} visit {k} f{f} obj {oi} px {int(m.sum())} animal {int(mk.sum())} -> {why} ' + json.dumps({q: inf.get(q) for q in ('n', 'chg0', 'chg', 'unk', 'lfr', 'gmed', 'nmul', 'nadd', 'DP', 'ext', 'side', 'ntrim') if q in inf})
            print(ln); rows.append(ln)
            neu = half((cl >= 1) & (cl <= 3))
            img = cv2.resize(clip.img(f), (360, 640))
            pan = panel(img, [m], half(cl >= 10), neu, [], [f'{tag} f{f} T61 S3 hit', why[:44], f'lfr {inf.get("lfr")} gmed {inf.get("gmed")}'])
            cv2.imwrite(f'{OUTD}/{tag}_v{k}_{f:05d}_o{oi}.jpg', pan)
print('SUMMARY', dict(summ))
print('LOST', [(v['tag'], v['k'], v['f0'], v['f1']) for v in lost])

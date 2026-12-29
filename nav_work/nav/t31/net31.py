"""t31/net31.py SETTING ARM: (1) net sanity: Be7f raw mask (t31 cache = before the F1 epi gate, as sim_eval7t's argmax) vs sim truth at the
net's 90x160: per frame with mover >= 20 net px: recall = mover share flagged, bg FP = non-mover share flagged; per domain and per source set
(seq039bTF / held039bTF / spd_realU / photo_test 9000s / 9100s / datagen_t7t / datagen_t13c) -> res/net31_SETTING.txt.
(2) draws 3 example frames (original | result: green truth outline, magenta net mask, red cross = lock, cyan = lock bbox) -> draw/."""
import sys, json, glob, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'); import sim31
T31 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'


def cache_masks(tag):
    out = {}
    for f in sorted(glob.glob(f'{T31}/cache/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])):
            sh = tuple(z[f'shape_{j}']); m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh)
            out[int(z[f'i_{j}'])] = m
    return out


def tonet(m):
    return cv2.resize(m.astype(np.float32), (90, 160), interpolation=cv2.INTER_AREA)


def sanity(st):
    lines = []; agg = {}
    for d in sim31.DOMAINS:
        for q in sim31.seqs(d):
            tag = q.replace('/', '__') + '_' + st; M = cache_masks(tag)
            if not M: continue
            Z = sim31.truth(q); src = q.split('/')[1]
            if src == 'photo_test': src = 'photo_old(9000s)' if int(q.split('/s')[-1]) < 9100 else 'photo_gen(9100s)'
            for i, m in M.items():
                if Z['unk'][i]: continue
                tr = tonet(Z['mv'][i]) > 0
                if tr.sum() < 20: continue
                pr = tonet(m) > 0.5
                a = agg.setdefault(src, [[], []]); a[0].append(pr[tr].mean()); a[1].append(pr[~tr].mean())
    lines.append(f'net Be7f raw mask (before F1 gate), setting {st}: per frame recall mean / flagged (>2%) / bg FP %')
    for k, (r, f) in agg.items():
        r = np.array(r); lines.append(f'{k:18s} frames {len(r):5d}  recall {100 * r.mean():5.1f}  flagged {100 * (r > 0.02).mean():5.1f}  bgFP {100 * np.nanmean(f):.2f}')
    txt = '\n'.join(lines); print(txt); open(f'{T31}/res/net31_{st}.txt', 'w').write(txt + '\n')


def draw(q, st, arm, i, name):
    tag = q.replace('/', '__') + '_' + st
    i = int(i); fr = [f for f in sim31.frames(q, st, i, i + 1)][0]; img = fr['bgr']; Z = sim31.truth(q)
    rows = [json.loads(l) for l in open(f'{T31}/out/{tag}.trk_{arm}.jsonl')]; r = rows[i]
    M = cache_masks(tag); j = i if i in M else max([k for k in M if k <= i], default=None)
    res = img.copy()
    if j is not None:
        mk = M[j] > 0; ov = res.copy(); ov[mk] = (255, 0, 255); res = cv2.addWeighted(res, 0.55, ov, 0.45, 0)
    cs, _ = cv2.findContours(Z['mv'][i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(res, cs, -1, (0, 255, 0), 2)
    if r['st'] == 'track' and r['u'] is not None:
        cv2.drawMarker(res, (int(r['u']), int(r['v'])), (0, 0, 255), cv2.MARKER_CROSS, 28, 3)
        if r['bb']: b = r['bb']; cv2.rectangle(res, (b[0], b[1]), (b[2], b[3]), (255, 255, 0), 1)
    cv2.putText(res, f"{q.split('/')[-1]} f{i} {r['st']} {r['path'][:14]} net@{j}", (4, 16), 0, 0.42, (0, 0, 255), 1)
    p = f'{T31}/draw/{name}.jpg'; cv2.imwrite(p, np.hstack([img, res])); print('drawn', p); return p


if __name__ == '__main__':
    if sys.argv[1] == 'draw': draw(*sys.argv[2:7])
    elif sys.argv[1] != 'examples': sanity(sys.argv[1])


def examples(st, arm):
    """3 sanity drawings: a lock on target in photo, in style, and a wrong lock in t13c (else simreal), middle of the longest such run."""
    out = []
    for dom, want in (('photo', 'on'), ('style', 'on'), ('t13c', 'wrong'), ('simreal', 'wrong')):
        if len(out) == 3: break
        best = None
        for q in sim31.seqs(dom):
            f = f"{T31}/sc/{q.replace('/', '__')}_{st}_{arm}.npz"
            if not os.path.exists(f): continue
            z = np.load(f); m = (z['trk'] & z['vis'] & z['on']) if want == 'on' else (z['trk'] & ~z['on'])
            m = m & (np.arange(len(m)) > 20)
            if m.sum() and (best is None or m.sum() > best[0]): best = (int(m.sum()), q, int(np.nonzero(m)[0][len(np.nonzero(m)[0]) // 2]))
        if best: out.append(draw(best[1], st, arm, best[2], f"sanity_{dom}_{want}_{best[1].split('/')[-1]}_f{best[2]}"))
    return out


if __name__ == '__main__' and sys.argv[1] == 'examples': examples(sys.argv[2], sys.argv[3])

"""t7g/draw_g.py MODE N: N examples per main wrong-lock class (cls/why from cls_TAG_MODE.json, all 4 recordings), each
original | net output (red = net 'moving', green = truth box bbox) | lock (red cross / magenta object bbox; arrow at the
border when the lock point is off the picture), at the wrong run's middle frame. Out t7g/draw/CLASS_TAG_fI.jpg."""
import sys, json, glob, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, RUNS
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7g'
mode, N = sys.argv[1], int(sys.argv[2])
TAGS = ['t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9']
CL = ['off_image/coast', 'floor/net', 'floor/coast', 'wall/net', 'near_mover/net', 'none/net']
suf = mode.split('Be7f')[-1]
picked = {c: [] for c in CL}
for ti, tag in enumerate(TAGS):
    r = json.load(open(f'{OUT}/cls_{tag}_{mode}.json'))
    byi = {x['i']: x for x in r['rows']}
    for o in r['onsets']:
        mids = [j for j in range(o['i'], o['i'] + max(1, int(o['dur'] * 16.67))) if j in byi]
        if not mids: continue
        x = byi[mids[len(mids) // 2]]; c = f"{x['cls']}/{x['why']}"
        if c in picked and o['dur'] >= 0.5: picked[c].append((o['dur'] * (1 + 0.37 * ti) % 7, tag, x, o))
paths = []
for c in CL:
    L = sorted(picked[c], key=lambda z: -z[0])
    seen = set(); sel = []
    for z in L:
        if z[1] in seen: continue
        seen.add(z[1]); sel.append(z)
        if len(sel) >= N: break
    for _, tag, x, o in sel:
        D = load(tag); F = D['F']; Z = np.load(f'{RUNS}/{tag}.truth.npz')
        K = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_{mode}.jsonl')]
        i = x['i']; k = K[i]
        im = cv2.imread(F['path'][i])
        dumps = sorted(glob.glob(f'{OUT}/dump/{tag}{suf}_c*.npz')); mk = None
        for p in dumps:
            z = np.load(p); js = np.nonzero(z['i'] <= i)[0]
            if len(js) and (i - z['i'][js[-1]]) < 2:
                mk = np.unpackbits(z['mask'][js[-1]])[:640 * 360].reshape(640, 360).astype(bool); ep = z['epi'][js[-1]].astype(np.float32)
        b = im.copy()
        if mk is not None: b[mk] = (0.4 * b[mk] + (0, 0, 153)).astype(np.uint8)
        if np.isfinite(Z['x0'][i]): cv2.rectangle(b, (int(Z['x0'][i]), int(Z['y0'][i])), (int(Z['x1'][i]), int(Z['y1'][i])), (0, 255, 0), 1)
        c3 = im.copy()
        if k['bb']: cv2.rectangle(c3, tuple(k['bb'][:2]), tuple(k['bb'][2:]), (255, 0, 255), 2)
        uu, vv = k['u'], k['v']
        if 0 <= uu < 360 and 0 <= vv < 640: cv2.drawMarker(c3, (int(uu), int(vv)), (0, 0, 255), cv2.MARKER_CROSS, 26, 3)
        else:
            pu, pv = int(np.clip(uu, 8, 351)), int(np.clip(vv, 8, 631))
            cv2.arrowedLine(c3, (180, 320), (pu, pv), (0, 0, 255), 3, tipLength=0.08)
            cv2.putText(c3, f'lock at ({uu:.0f},{vv:.0f})', (4, 620), 0, 0.5, (0, 0, 255), 1)
        if np.isfinite(Z['x0'][i]): cv2.rectangle(c3, (int(Z['x0'][i]), int(Z['y0'][i])), (int(Z['x1'][i]), int(Z['y1'][i])), (0, 255, 0), 1)
        txt = f"{tag} f{i} {c} {x['geom']} cam:{x['cam']} onset:{o['onset']} dur{o['dur']:.1f}s miss{k['misses']}"
        pan = np.hstack([im, np.full((640, 4, 3), 255, np.uint8), b, np.full((640, 4, 3), 255, np.uint8), c3])
        cv2.rectangle(pan, (0, 0), (pan.shape[1], 22), (0, 0, 0), -1); cv2.putText(pan, txt, (4, 16), 0, 0.45, (255, 255, 255), 1)
        cv2.putText(pan, 'original', (4, 40), 0, 0.5, (0, 255, 255), 1); cv2.putText(pan, 'net (red)', (368, 40), 0, 0.5, (0, 255, 255), 1); cv2.putText(pan, 'lock', (732, 40), 0, 0.5, (0, 255, 255), 1)
        p = f"{OUT}/draw/{c.replace('/', '_')}_{tag}_f{i}.jpg"; cv2.imwrite(p, pan); paths.append(p)
print('\n'.join(paths))

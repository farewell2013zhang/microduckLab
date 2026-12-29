"""t7g/video_g.py TAG MODE SEGS(i0-i1,...) OUT: original | net (red) + truth box (green) | lock (cross / magenta box; arrow if off-image), status bar."""
import sys, json, glob, numpy as np, cv2, subprocess
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, RUNS
G = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7g'
tag, mode, segs, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
suf = mode.split('Be7f')[-1]
D = load(tag); F = D['F']; Z = np.load(f'{RUNS}/{tag}.truth.npz')
K = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_{mode}.jsonl')]
cls = {x['i']: x for x in json.load(open(f'{G}/cls_{tag}_{mode}.json'))['rows']}
dumps = [np.load(p) for p in sorted(glob.glob(f'{G}/dump/{tag}{suf}_c*.npz'))]
tmp = out + '.raw.mp4'; vw = None
for s in segs.split(','):
    i0, i1 = map(int, s.split('-'))
    for i in range(i0, i1):
        im = cv2.imread(F['path'][i]); k = K[i]
        b = im.copy()
        for z in dumps:
            js = np.nonzero(z['i'] <= i)[0]
            if len(js) and i - z['i'][js[-1]] < 2:
                mk = np.unpackbits(z['mask'][js[-1]])[:640 * 360].reshape(640, 360).astype(bool)
                b[mk] = (0.4 * b[mk] + (0, 0, 153)).astype(np.uint8)
        c3 = im.copy(); box = np.isfinite(Z['x0'][i])
        for p in (b, c3):
            if box: cv2.rectangle(p, (int(Z['x0'][i]), int(Z['y0'][i])), (int(Z['x1'][i]), int(Z['y1'][i])), (0, 255, 0), 2)
        st = k.get('st')
        if st == 'track':
            if k.get('bb'): cv2.rectangle(c3, tuple(k['bb'][:2]), tuple(k['bb'][2:]), (255, 0, 255), 2)
            uu, vv = k['u'], k['v']
            if uu is not None and np.isfinite(uu) and 0 <= uu < 360 and 0 <= vv < 640:
                cv2.drawMarker(c3, (int(uu), int(vv)), (0, 0, 255), cv2.MARKER_CROSS, 26, 3)
            elif uu is not None and np.isfinite(uu):
                cv2.arrowedLine(c3, (180, 320), (int(np.clip(uu, 8, 351)), int(np.clip(vv, 8, 631))), (0, 0, 255), 3, tipLength=0.08)
        x = cls.get(i)
        if st != 'track': lab, col = 'NOT TRACKING', (160, 160, 160)
        elif x is None: lab, col = 'ON TARGET', (0, 200, 0)
        else: lab, col = f"WRONG: {x['cls']} ({x['why']})", (0, 0, 255)
        pan = np.hstack([im, np.full((640, 4, 3), 255, np.uint8), b, np.full((640, 4, 3), 255, np.uint8), c3])
        bar = np.zeros((60, pan.shape[1], 3), np.uint8)
        cv2.putText(bar, f"{tag} f{i} t={i/16.67:.1f}s cam:{x['cam'] if x else ''}", (6, 22), 0, 0.6, (255, 255, 255), 1)
        cv2.putText(bar, lab, (6, 50), 0, 0.8, col, 2)
        cv2.putText(bar, 'original | net=red, truth=green | tracker lock=red cross', (430, 22), 0, 0.5, (0, 255, 255), 1)
        fr = np.vstack([bar, pan])
        if vw is None: vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), 8, (fr.shape[1], fr.shape[0]))
        vw.write(fr)
    for _ in range(8): vw.write(np.zeros_like(fr))
vw.release()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', out], check=True)
import os; os.remove(tmp); print(out)

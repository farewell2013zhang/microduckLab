"""t34/draw34.py ARM SIMARM [K]: images (original | result) for the K longest remaining wrong-lock segments of ARM on twin (12 recs) and of
SIMARM on sim (E; 5 domains + long), plus every target wrongly marked static (first frame per track, from res/ana_ARM.json; up to K each).
Result panel: truth green (twin v19 box / sim mover pixels), lock red (point + box when tracking), static-marked blobs blue boxes.
Out t34/draw/*.jpg; paths printed and written to res/draw34_ARM.txt."""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; T34 = f'{N}/t34'
sys.path.insert(0, f'{N}/t7q'); sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, T34)
import common, sim31, sim34  # noqa
common.RUNS = f'{N}/t9/runs'; _ld = common.load; common.load = lambda t, runs=common.RUNS: _ld(t, runs)
from ana34 import RECS, smlog


def segs(trk, on, minlen=3):
    w = trk & ~on; out = []; i = 0; n = len(w)
    while i < n:
        if w[i]:
            j = i
            while j < n and w[j]: j += 1
            if j - i >= minlen: out.append((j - i, i, j))
            i = j
        else: i += 1
    return out


def panel(bgr, truth_fn, u, v, trk, S, label):
    a = bgr.copy(); b = bgr.copy()
    truth_fn(b)
    for s in S or []:
        cv2.rectangle(b, (int(s[5]), int(s[6])), (int(s[7]), int(s[8])), (255, 80, 0), 2)
    if trk and np.isfinite(u): cv2.circle(b, (int(u), int(v)), 9, (0, 0, 255), 3); cv2.circle(b, (int(u), int(v)), 2, (0, 0, 255), -1)
    im = np.concatenate([a, np.full((a.shape[0], 6, 3), 255, np.uint8), b], 1)
    cv2.putText(im, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2); cv2.putText(im, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return im


def twin_img(arm, t, i, why):
    F = np.load(f'{T34}/sc/frames_{t}_rp_{arm}_v19.npz'); Z = np.load(f'{N}/t19/truth/{t}.truth19.npz')
    fr = next(common.frames(t, i, i + 1)); S = smlog(f'{T34}/out/{t}.sm_rp_{arm}.jsonl')
    Sn = S.get(i) or S.get(i - 1)

    def tr(b):
        if Z['inview'][i] and np.isfinite(Z['x0'][i]):
            cv2.rectangle(b, (int(Z['x0'][i]), int(Z['y0'][i])), (int(Z['x1'][i]), int(Z['y1'][i])), (0, 220, 0), 2)
    p = f'{T34}/draw/{arm}_{why}_{t}_f{i}.jpg'
    cv2.imwrite(p, panel(fr['bgr'], tr, F['u'][i], F['v'][i], F['trk'][i], Sn, f'{t} f{i} {why} speed {Z["speed"][i]:.2f} still {Z["still_s"][i]:.1f}s'))
    return p


def sim_img(arm, q, st, i, why):
    tag = q.replace('/', '__') + '_' + st
    F = np.load(f'{T34}/sc/{tag}_{arm}.npz'); Z = sim31.truth(q); fr = next(sim31.frames(q, st, i, i + 1)); S = smlog(f'{T34}/out/{tag}.sm_{arm}.jsonl')
    Sn = S.get(i) or S.get(i - 1)

    def tr(b):
        m = Z['mv'][i].astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(b, cs, -1, (0, 220, 0), 2)
    p = f'{T34}/draw/{arm}_{why}_{tag}_f{i}.jpg'
    cv2.imwrite(p, panel(fr['bgr'], tr, F['u'][i], F['v'][i], F['trk'][i], Sn, f'{q.split("/")[-1]} {st} f{i} {why} speed {Z["speed"][i]:.2f}'))
    return p


if __name__ == '__main__':
    arm, sa = sys.argv[1], sys.argv[2]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    os.makedirs(f'{T34}/draw', exist_ok=True); P = []
    A = []
    for t in RECS:
        F = np.load(f'{T34}/sc/frames_{t}_rp_{arm}_v19.npz'); A += [(L, t, i0, i1) for L, i0, i1 in segs(F['trk'], F['on'])]
    for L, t, i0, i1 in sorted(A, reverse=True)[:K]: P.append(twin_img(arm, t, (i0 + i1) // 2, f'wrong{L}'))
    an = json.load(open(f'{T34}/res/ana_{arm}.json')); seen = set()
    for t, i, tid in an['twin'].get('fm_list', []):
        if (t, tid) in seen or len(seen) >= K: continue
        seen.add((t, tid)); P.append(twin_img(arm, t, i, 'falsestatic'))
    if sa != '-':
        A = []
        for dom in ['simrec', 'simreal', 'photo', 'style', 't13c', 'long']:
            for q in sim31.seqs(dom):
                f = f"{T34}/sc/{q.replace('/', '__')}_E_{sa}.npz"
                if os.path.exists(f):
                    F = np.load(f); A += [(L, q, i0, i1) for L, i0, i1 in segs(F['trk'], F['on'])]
        for L, q, i0, i1 in sorted(A, reverse=True)[:K]: P.append(sim_img(sa, q, 'E', (i0 + i1) // 2, f'wrong{L}'))
        seen = set()
        for st in ('E', 'S'):
            for q, st_, i, tid in an.get(f'sim_{st}', {}).get('fm_list', []):
                if (q, st_, tid) in seen or len(seen) >= K: continue
                seen.add((q, st_, tid)); P.append(sim_img(sa, q, st_, i, 'falsestatic'))
    open(f'{T34}/res/draw34_{arm}.txt', 'w').write('\n'.join(P) + '\n'); print('\n'.join(P))

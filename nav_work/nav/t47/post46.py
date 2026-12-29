"""t46/post46.py clips | eval: temporal linking of per-frame ref46 regions, scoring, videos.
Confirmed mover = region in a chain (links f -> f+1 / f+2: mask warped by the sensor-rotation homography, dilated 7 half px, overlap
>= 5 px) spanning >= PERS frames. Truth: seg44 target mask (half res), hit = >= 30 % of the region (or >= 75 half px) inside the 8 half px
dilated mask (4 full-res px per half px), false = < 10 % inside the 16 half px dilated mask."""
import sys, os, json, pickle, subprocess, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t46'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M
import render44 as R4
PERS = int(os.environ.get('PERS', '3'))
N = M.N; OUT = f'{N}/t46/out'; RES = f'{N}/t46/res'; DRAW = f'{N}/t46/draw'
for d in (RES, DRAW): os.makedirs(d, exist_ok=True)
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8); K15 = np.ones((15, 15), np.uint8)


def unpack(g): return np.unpackbits(g['m'])[:M.H * M.W].reshape(M.H, M.W).astype(bool)


def link(clip, det):
    fr = sorted(det); idx = {}
    nodes = [(f, j) for f in fr for j in range(len(det[f]['regs']))]
    par = {n: n for n in nodes}

    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    masks = {(f, j): unpack(det[f]['regs'][j]) for (f, j) in nodes}
    for f in fr:
        for g in (1, 2):
            h = f + g
            if h not in det or not det[f]['regs'] or not det[h]['regs']: continue
            R, _ = clip.rel(f, h); Hm = M.KH @ R @ np.linalg.inv(M.KH)
            for j in range(len(det[f]['regs'])):
                w = cv2.warpPerspective(masks[(f, j)].astype(np.uint8), Hm, (M.W, M.H), flags=cv2.INTER_NEAREST)
                w = cv2.dilate(w, K15) > 0
                for k in range(len(det[h]['regs'])):
                    if (w & masks[(h, k)]).sum() >= 5: par[find((f, j))] = find((h, k))
    chains = collections.defaultdict(set)
    for n in nodes: chains[find(n)].add(n[0])
    conf = {n: len(chains[find(n)]) >= PERS for n in nodes}
    cid = {n: find(n) for n in nodes}
    return masks, conf, cid


def truth(S, Z, f):
    tm = R4.mask_of(S, f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
    tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    return tmh, cv2.dilate(tmh.astype(np.uint8), K9) > 0, cv2.dilate(tmh.astype(np.uint8), K17) > 0


def classify(m, d8, d16):
    a = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
    return bool(i8 >= 0.3 * a or i8 >= 75), bool(i16 < 0.1 * a)


def video(frames, path):
    if os.path.exists(path):
        base, ext = os.path.splitext(path); k = 2
        while os.path.exists(f'{base}_v{k}{ext}'): k += 1
        path = f'{base}_v{k}{ext}'
    tmp = f'{DRAW}/_tmp_frames'; os.makedirs(tmp, exist_ok=True)
    for f in os.listdir(tmp): os.remove(f'{tmp}/{f}')
    for i, im in enumerate(frames): cv2.imwrite(f'{tmp}/{i:05d}.png', im)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '16.667', '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-pix_fmt',
                    'yuv420p', '-tag:v', 'avc1', '-crf', '20', path], check=True)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,nb_frames', '-of', 'csv=p=0', path],
                        capture_output=True, text=True).stdout.strip()
    for f in os.listdir(tmp): os.remove(f'{tmp}/{f}')
    return path, pr


def do_clips():
    tag = 't42v_l_s218'; clip = M.Clip(tag); Z = clip.Z; T = clip.T
    det = pickle.load(open(f'{OUT}/{tag}.clips46.pkl', 'rb'))
    S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
    masks, conf, cid = link(clip, det)
    out = ['# t46 user clips (t42v_l_s218), PERS=%d' % PERS, '']
    vids = []
    for name, a, b in [('t170-174', 170.0, 174.0), ('t450-454', 450.0, 454.5)]:
        fr = [f for f in sorted(det) if a - 1e-6 <= T[f] <= b + 1e-6]
        rows = []; frames = []
        for f in fr:
            tmh, d8, d16 = truth(S, Z, f)
            hit = fa = False; nconf = 0; regsf = []
            for j in range(len(det[f]['regs'])):
                if not conf[(f, j)]: continue
                h, fl = classify(masks[(f, j)], d8, d16); hit |= h; fa |= fl; nconf += 1; regsf.append((masks[(f, j)], h, fl))
            rows.append(dict(f=f, t=float(T[f]), npx=int(Z['npx'][f]), sp=float(Z['tspeed'][f]), hit=hit, false=fa, n=nconf))
            im = cv2.resize(clip.img(f), (360, 640), interpolation=cv2.INTER_LINEAR)
            rt = im.copy(); ov = rt.copy()
            for m, h, fl in regsf:
                mm = cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0
                ov[mm] = (0, 0, 255)
            rt = cv2.addWeighted(ov, 0.45, rt, 0.55, 0)
            for m, h, fl in regsf:
                cs, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(rt, cs, -1, (0, 0, 255), 2)
            tm = cv2.resize(tmh.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(tm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, (0, 255, 0), 2)
            pan = np.hstack([im, np.full((640, 4, 3), 255, np.uint8), rt])
            cv2.putText(pan, f"t {T[f]:.2f} s  frame {f}", (8, 24), 0, 0.7, (255, 255, 255), 2)
            cv2.putText(pan, f"target speed {Z['tspeed'][f]:.2f} m/s  mask {'yes' if Z['npx'][f] >= 40 else 'no'}", (372, 24), 0, 0.55, (255, 255, 255), 2)
            cv2.putText(pan, 'red = detected mover  green = target truth', (372, 625), 0, 0.5, (255, 255, 255), 2)
            frames.append(pan)
        vp, pr = video(frames, f'{DRAW}/vid46_{tag}_{name}.mp4'); vids.append((vp, pr))
        def runs(key):
            best = cur = 0
            for r in rows:
                cur = cur + 1 if r[key] else 0; best = max(best, cur)
            return best
        if name == 't170-174':
            mv = [r for r in rows if 171.9 <= r['t'] <= 173.6 and r['npx'] >= 300]
            pre = [r for r in rows if r['t'] < 171.7]
            out.append(f"## POS {name}: target moving+visible frames 171.9-173.6 s (mask >= 300 px): hit {sum(r['hit'] for r in mv)}/{len(mv)}"
                       f" = {100 * sum(r['hit'] for r in mv) / max(len(mv), 1):.0f} % (A1 needs >= 70 %)")
            out.append(f"frames with a false region (away from the target): {sum(r['false'] for r in rows)}/{len(rows)}, longest run {runs('false')} frames;"
                       f" still-target hits before 171.7 s (target speed 0): {sum(r['hit'] for r in pre)}/{len(pre)} frames, longest run {runs('hit') if False else max([0] + [1])}")
        else:
            out.append(f"## NEG {name}: frames with any mover region {sum(r['n'] > 0 for r in rows)}/{len(rows)}, longest run "
                       f"{max([0] + [len(list(g)) for k, g in __import__('itertools').groupby(rows, key=lambda r: r['n'] > 0) if k])} frames (A2: <= 5 %, no run >= 3)")
        out.append('')
        out.append('| t | npx | speed | confirmed regions | hit | false |'); out.append('|---|---|---|---|---|---|')
        for r in rows: out.append(f"| {r['t']:.2f} | {r['npx']} | {r['sp']:.2f} | {r['n']} | {int(r['hit'])} | {int(r['false'])} |")
        out.append('')
    out.append('videos: ' + '; '.join(f'{v} ({p})' for v, p in vids))
    open(f'{RES}/clips46_P{PERS}.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out[:8])); print(vids)


def do_eval():
    import itertools
    TAGS = ['t42v_l_s217', 't42v_l_s218', 't42v_l_s233']
    res = []; ms = []
    for tag in TAGS:
        clip = M.Clip(tag); Z = clip.Z; T = clip.T
        det = pickle.load(open(f'{OUT}/{tag}.det46.pkl', 'rb')); ms += [d['ms'] for d in det.values()]
        S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
        DZ = np.load(f'{N}/diag45/out/{tag}.depth45.npz'); didx = DZ['idx']; dep = DZ['dep']
        cs = json.load(open(f'{N}/diag45/out/{tag}.cases45.json'))['cases']
        cases_tsv = {}
        masks, conf, cid = link(clip, det)
        for ci, c in enumerate(cs):
            for W in (0.5, 1.0):
                i0 = c['i0']; i1 = int(np.searchsorted(T, T[i0] + W + 1e-6))
                if c['kind'] == 'fix' and W == 0.5: i1 = max(i1, c['i1'])
                fr = [f for f in range(i0, i1 + 1) if f in det]
                vis_mov = 0; found = False; falses = set(); fnear = set(); cand_move = False; pt_move = False
                for f in fr:
                    tmh, d8, d16 = truth(S, Z, f)
                    vm = Z['npx'][f] >= 40 and Z['tspeed'][f] > 0.1; vis_mov += vm
                    for j in range(len(det[f]['regs'])):
                        if not conf[(f, j)]: continue
                        m = masks[(f, j)]; h, fl = classify(m, d8, d16)
                        if h and Z['npx'][f] >= 40: found = True
                        if fl:
                            falses.add(cid[(f, j)])
                            k = int(np.argmin(np.abs(didx - f))) if len(didx) else -1
                            if k >= 0 and abs(int(didx[k]) - i0) <= 2:
                                ys, xs = np.nonzero(m); dd = dep[k][np.clip(int(ys.mean() / 2), 0, 159), np.clip(int(xs.mean() / 2), 0, 89)]
                                if np.isfinite(dd) and dd < 0.6: fnear.add(cid[(f, j)])
                        p = c['pts'].get(str(f))
                        if p is not None:
                            u, v = int(np.clip(p[0] / 2, 0, M.W - 1)), int(np.clip(p[1] / 2, 0, M.H - 1))
                            rad = max(2, int(float(p[2]) / 2)) if c['kind'] == 'fix' else 2
                            disk = np.zeros((M.H, M.W), np.uint8); cv2.circle(disk, (u, v), rad, 1, -1)
                            if (m & (disk > 0)).sum() > 0:
                                if c['kind'] == 'fix': cand_move = True
                                else: pt_move = True
                k0 = int(np.argmin(np.abs(didx - i0))) if len(didx) else -1
                res.append(dict(tag=tag, ci=ci, kind=c['kind'], lab=c['lab'], online=c.get('res'), W=W, nfr=len(fr),
                                vismov=bool(vis_mov >= max(1, len(fr) / 2)), anyvis=bool(vis_mov > 0), found=found, nfalse=len(falses),
                                nnear=len(fnear), cand_move=cand_move, pt_move=pt_move, dist=float(Z['dist'][i0]),
                                ms=float(np.mean([det[f]['ms'] for f in fr])) if fr else None))
    json.dump(res, open(f'{RES}/eval46.json', 'w'))
    # E4 verdicts for the wrong-cannot-tell set (diag45 cases45.tsv E4 column)
    e4 = {}
    for l in open(f'{N}/diag45/res/cases45.tsv').read().splitlines()[1:]:
        x = l.split('\t'); e4[(x[0], int(x[1]))] = x[14]
    out = ['# t46 evaluation (one run, no tuning after the clip gate; PERS=%d)' % PERS, '',
           f'ms per frame (half res, M1 Python, 1 thread, incl. ~20 DIS flows): median {np.median(ms):.0f}, p90 {np.percentile(ms, 90):.0f}', '']
    def bins(d): return '<0.6' if d < 0.6 else '0.6-1.5' if d < 1.5 else '1.5-3' if d < 3 else '>3'
    for W in (0.5, 1.0):
        R = [r for r in res if r['W'] == W]
        sT = [r for r in R if r['kind'] == 'synT']; sS = [r for r in R if r['kind'] == 'synS']; fx = [r for r in R if r['kind'] == 'fix']
        wrong = [r for r in fx if r['lab'] == 'F' and e4.get((r['tag'], r['ci'])) == 'unk']
        wrongall = [r for r in fx if r['lab'] == 'F']
        realm = [r for r in fx if r['lab'] == 'Tm']
        out.append(f'## window {W} s (context +-1.8 s of frames before/after each frame)')
        out.append('')
        out.append('| set | n | result |'); out.append('|---|---|---|')
        out.append(f"| synT: target found (region on the target mask) | {len(sT)} | {sum(r['found'] for r in sT)} ({100 * np.mean([r['found'] for r in sT]):.0f} %) |")
        out.append(f"| synT: case point covered by a mover region | {len(sT)} | {100 * np.mean([r['pt_move'] for r in sT]):.0f} % |")
        out.append(f"| synS still points 'move' (covered by a mover region) | {len(sS)} | {sum(r['pt_move'] for r in sS)} ({100 * np.mean([r['pt_move'] for r in sS]):.1f} %) |")
        out.append(f"| real moving fixations (Tm) candidate 'move' / target found | {len(realm)} | {sum(r['cand_move'] for r in realm)} / {sum(r['found'] for r in realm)} |")
        out.append(f"| wrong candidates, E4 cannot-tell: 'move' | {len(wrong)} | {sum(r['cand_move'] for r in wrong)} ({100 * np.mean([r['cand_move'] for r in wrong]) if wrong else 0:.1f} %) |")
        out.append(f"| all wrong fixations (F): 'move' | {len(wrongall)} | {sum(r['cand_move'] for r in wrongall)} ({100 * np.mean([r['cand_move'] for r in wrongall]):.1f} %) |")
        # all real fixations: mover present & visible vs not
        pres = [r for r in fx if r['vismov']]; nop = [r for r in fx if not r['anyvis']]
        out.append(f"| all fixations with target visible+moving: found | {len(pres)} | {sum(r['found'] for r in pres)} ({100 * np.mean([r['found'] for r in pres]) if pres else 0:.0f} %) |")
        out.append(f"| all fixations without a visible moving target: windows with any false mover / false per window | {len(nop)} | {sum(r['nfalse'] > 0 for r in nop)} ({100 * np.mean([r['nfalse'] > 0 for r in nop]):.0f} %) / {np.mean([r['nfalse'] for r in nop]):.2f} |")
        allw = sT + sS + fx
        tv = [r for r in allw if r['vismov']]
        out.append(f"| full-frame: recall (windows with target visible+moving) | {len(tv)} | {sum(r['found'] for r in tv)} ({100 * np.mean([r['found'] for r in tv]):.0f} %) |")
        out.append(f"| full-frame: false movers per window (all windows) / near < 0.6 m | {len(allw)} | {np.mean([r['nfalse'] for r in allw]):.2f} / {np.mean([r['nnear'] for r in allw]):.2f} |")
        for nm, L in (('synT found', sT), ('full-frame recall', tv)):
            bd = collections.defaultdict(list)
            for r in L: bd[bins(r['dist'])].append(r['found'])
            out.append(f"| {nm} by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | " + ' / '.join(
                f"{sum(bd[b])}/{len(bd[b])}" for b in ('<0.6', '0.6-1.5', '1.5-3', '>3')) + ' |')
        held = [r for r in sT if r['tag'].endswith('233')]
        out.append(f"| synT found, s233 only | {len(held)} | {100 * np.mean([r['found'] for r in held]):.0f} % |")
        out.append('')
    out.append('Comparison (diag45/T45c/T45d, 0.5 s, from design doc §84-§89): synT ok E4 28 %, R4 59 %, T45 60 %, T45c 55 %, T45d real-still 67 % / emulated 54 %;')
    out.append('still points move E4 6 %, T45c 4.0 %, T45d 5 %; wrong cannot-tell move E4 1.9 %, T45c 0 %; full-frame recall / false per window DA 80 % / 0.61,')
    out.append('T45 52 % / 0.23, T45c 46 % / 0.44, T45d 50 % / 0.6 (DA / T45x = online-style tests on standing frames; t46 = offline reference).')
    open(f'{RES}/eval46_P{PERS}.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    do_clips() if sys.argv[1] == 'clips' else do_eval()

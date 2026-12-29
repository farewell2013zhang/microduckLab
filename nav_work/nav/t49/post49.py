"""t49/post49.py SET: scoring of the frozen T49 detector (eval49 chunks of SET tune|held) -> res/eval49_SET.md/.json, worst-case PNGs + H.264 videos in draw/eval/."""
import sys, os, json, pickle, glob, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q
import render44 as R4
import eval49 as E, subprocess
N = M.N; D = f'{N}/t49'; RES = f'{D}/res'; DRAW = f'{D}/draw/eval'
K9 = E.K9; K17 = E.K17


def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)


def classify(m, d8, d16):
    a = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
    return bool(i8 >= 0.3 * a or i8 >= 75), bool(i16 < 0.1 * a)


def bins(d): return '<0.6' if d < 0.6 else '0.6-1.5' if d < 1.5 else '1.5-3' if d < 3 else '>3'


def main(sset):
    os.makedirs(DRAW, exist_ok=True)
    fails = glob.glob(f'{E.OUT}/*.fail')
    res = []; ms_w = []; iou_hit = []; iou_all = []; stillflag = [0, 0]; fev = {}; seg_rows = []; miss_runs = []; false_ev = collections.defaultdict(list)
    per_tag = {}; still_ev = []
    for tag in E.SETS[sset]:
        clip = M.Clip(tag); Z = clip.Z; T = clip.T
        S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
        DZ = np.load(f'{N}/diag45/out/{tag}.depth45.npz'); didx = DZ['idx']; dep = DZ['dep']
        cs = E.cases_of(tag)
        FR = {}; chunk_of = {}
        for fn in sorted(glob.glob(f'{E.OUT}/{tag}_*.pkl')):
            c = pickle.load(open(fn, 'rb')); ms_w.append((c['ms'], c['b'] - c['a'] + 1))
            for f, v in c['frames'].items(): FR[f] = [(oi, p) for oi, p in v]; chunk_of[f] = (c['a'], c['b'])
        tcache = {}
        def truth(f):
            if f not in tcache:
                tm = R4.mask_of(S, f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
                tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
                tcache[f] = (tmh, cv2.dilate(tmh.astype(np.uint8), K9) > 0, cv2.dilate(tmh.astype(np.uint8), K17) > 0)
            return tcache[f]
        per_tag[tag] = (clip, FR, chunk_of, truth)
        evalf = set()
        for ci, c in enumerate(cs):
            for W in (0.5, 1.0):
                i0, i1 = E.windows(tag, T, c, W)
                fr = [f for f in range(i0, i1 + 1) if f in FR]
                evalf.update(fr)
                vis_mov = 0; found = False; falses = set(); fnear = set(); cand_move = False; pt_move = False
                for f in fr:
                    tmh, d8, d16 = truth(f)
                    vm = Z['npx'][f] >= 40 and Z['tspeed'][f] > 0.1; vis_mov += vm
                    for oi, p in FR[f]:
                        m = unpack(p); h, fl = classify(m, d8, d16)
                        if h and Z['npx'][f] >= 40: found = True
                        if fl:
                            cid = (chunk_of[f], oi); falses.add(cid)
                            k = int(np.argmin(np.abs(didx - f))) if len(didx) else -1
                            if k >= 0 and abs(int(didx[k]) - i0) <= 2:
                                ys, xs = np.nonzero(m); dd = dep[k][np.clip(int(ys.mean() / 2), 0, 159), np.clip(int(xs.mean() / 2), 0, 89)]
                                if np.isfinite(dd) and dd < 0.6: fnear.add(cid)
                        pt = c['pts'].get(str(f))
                        if pt is not None:
                            u, v = int(np.clip(pt[0] / 2, 0, M.W - 1)), int(np.clip(pt[1] / 2, 0, M.H - 1))
                            rad = max(2, int(float(pt[2]) / 2)) if c['kind'] == 'fix' else 2
                            disk = np.zeros((M.H, M.W), np.uint8); cv2.circle(disk, (u, v), rad, 1, -1)
                            if (m & (disk > 0)).sum() > 0:
                                if c['kind'] == 'fix': cand_move = True
                                else: pt_move = True
                res.append(dict(tag=tag, ci=ci, kind=c['kind'], lab=c['lab'], W=W, nfr=len(fr), vismov=bool(vis_mov >= max(1, len(fr) / 2)),
                                anyvis=bool(vis_mov > 0), found=found, nfalse=len(falses), nnear=len(fnear), cand_move=cand_move,
                                pt_move=pt_move, dist=float(Z['dist'][i0])))
        # per-frame: IoU, still flags, false events, miss runs (over every evaluated frame once)
        hitf = {}
        for f in sorted(evalf):
            tmh, d8, d16 = truth(f); sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f])
            hit = False; bi = 0.0
            for oi, p in FR[f]:
                m = unpack(p); h, fl = classify(m, d8, d16)
                if h and sp >= 0.05 and npx >= 40: hit = True; bi = max(bi, Q.iou(m, tmh))
                if fl: false_ev[(tag, chunk_of[f], oi)].append((f, int(m.sum())))
                if sp < 0.05 and npx >= 40 and h and E.still_wrong(Z, T, f): stillflag[0] += 1; still_ev.append((tag, f))
            if sp < 0.05 and npx >= 40: stillflag[1] += 1
            hitf[f] = hit
            if npx >= 300 and sp > 0.1:
                iou_all.append(bi if hit else 0.0)
                if hit: iou_hit.append(bi)
        # miss runs
        fl_ = sorted(evalf); run_ = []
        for f in fl_ + [None]:
            ok = f is not None and Z['npx'][f] >= 300 and Z['tspeed'][f] > 0.1 and not hitf[f] and (not run_ or f == run_[-1] + 1)
            if ok: run_.append(f)
            else:
                if run_: miss_runs.append((tag, run_[0], run_[-1], len(run_)))
                run_ = [f] if (f is not None and Z['npx'][f] >= 300 and Z['tspeed'][f] > 0.1 and not hitf[f]) else []
        # segment-level: truth segments of visible-moving frames (gaps <= 3 frames merged), onset valid only when preceded by non-moving frame
        vm = [f for f in fl_ if Z['npx'][f] >= 40 and Z['tspeed'][f] > 0.1]
        segs = []
        for f in vm:
            if segs and f - segs[-1][-1] <= 4 and all(g in evalf for g in range(segs[-1][-1] + 1, f)): segs[-1].append(f)
            else: segs.append([f])
        for sg in segs:
            if len(sg) < 5: continue
            f0, f1 = sg[0], sg[-1]
            pre = f0 - 1 in evalf and Z['tspeed'][f0 - 1] < 0.1 and Z['npx'][f0 - 1] >= 0
            post_ = f1 + 1 in evalf and Z['tspeed'][f1 + 1] < 0.1
            ch = chunk_of[f0]
            if f0 - ch[0] < 3 or ch[1] - f1 < 3: continue      # cut by chunk border
            hits = [f for f in range(f0, f1 + 1) if f in hitf and hitf[f]]
            row = dict(tag=tag, f0=f0, f1=f1, t0=float(T[f0]), n=len(sg), detected=bool(hits), onset_valid=bool(pre), stop_valid=bool(post_))
            if hits:
                h0, h1 = hits[0], hits[-1]
                row.update(start_err=h0 - f0, end_err=f1 - h1, h0=h0, h1=h1,
                           mid_miss=sum(1 for f in range(h0, h1 + 1) if f in hitf and Z['npx'][f] >= 300 and Z['tspeed'][f] > 0.1 and not hitf[f]),
                           mid_n=sum(1 for f in range(h0, h1 + 1) if f in hitf and Z['npx'][f] >= 300 and Z['tspeed'][f] > 0.1),
                           pre_flag=sum(1 for f in range(max(ch[0], f0 - 15), f0 - 3) if f in FR and Z['tspeed'][f] < 0.05 and Z['npx'][f] >= 40 and any(classify(unpack(p), truth(f)[1], truth(f)[2])[0] for _, p in FR[f])))
            seg_rows.append(row)
    json.dump(dict(res=res, seg=seg_rows, miss=miss_runs), open(f'{RES}/eval49_{sset}.json', 'w'), default=str)
    # ---------- table
    wts = np.array([w for _, w in ms_w], float); mss = np.array([m for m, _ in ms_w])
    msm = float((mss * wts).sum() / wts.sum())
    out = [f'# t49 evaluation, set {sset} ({" + ".join(E.SETS[sset])}); frozen detector seg49/ref48 {E.FROZEN} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic', '',
           f'ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean {msm:.0f}, chunk range {mss.min():.0f}-{mss.max():.0f} (n chunks {len(mss)}, frames {int(wts.sum())})', '']
    NW = 5 if sset == 'held' else 3
    if fails: out += [f'WARNING failed chunks: {len(fails)}', '']
    summ = {}
    for W in (0.5, 1.0):
        R = [r for r in res if r['W'] == W]
        sT = [r for r in R if r['kind'] == 'synT']; sS = [r for r in R if r['kind'] == 'synS']; fx = [r for r in R if r['kind'] == 'fix']
        wrongall = [r for r in fx if r['lab'] == 'F']; realm = [r for r in fx if r['lab'] == 'Tm']
        out += [f'## window {W} s (context +-2 s)', '', '| set | n | result |', '|---|---|---|']
        pr = lambda a: 100 * np.mean(a) if len(a) else 0
        out.append(f"| synT: target found (region on the target mask) | {len(sT)} | {sum(r['found'] for r in sT)} ({pr([r['found'] for r in sT]):.0f} %) |")
        out.append(f"| synT: case point covered by a mover region | {len(sT)} | {pr([r['pt_move'] for r in sT]):.0f} % |")
        out.append(f"| synS still points 'move' (covered by a mover region) | {len(sS)} | {sum(r['pt_move'] for r in sS)} ({pr([r['pt_move'] for r in sS]):.1f} %) |")
        out.append(f"| real moving fixations (Tm) candidate 'move' / target found | {len(realm)} | {sum(r['cand_move'] for r in realm)} / {sum(r['found'] for r in realm)} |")
        out.append(f"| all wrong fixations (F): 'move' | {len(wrongall)} | {sum(r['cand_move'] for r in wrongall)} ({pr([r['cand_move'] for r in wrongall]):.1f} %) |")
        pres = [r for r in fx if r['vismov']]; nop = [r for r in fx if not r['anyvis']]
        out.append(f"| all fixations with target visible+moving: found | {len(pres)} | {sum(r['found'] for r in pres)} ({pr([r['found'] for r in pres]):.0f} %) |")
        out.append(f"| all fixations without a visible moving target: windows with any false mover / false per window | {len(nop)} | {sum(r['nfalse'] > 0 for r in nop)} ({pr([r['nfalse'] > 0 for r in nop]):.0f} %) / {np.mean([r['nfalse'] for r in nop]):.2f} |")
        allw = sT + sS + fx; tv = [r for r in allw if r['vismov']]
        out.append(f"| full-frame: recall (windows with target visible+moving) | {len(tv)} | {sum(r['found'] for r in tv)} ({pr([r['found'] for r in tv]):.0f} %) |")
        out.append(f"| full-frame: false movers per window (all windows) / near < 0.6 m | {len(allw)} | {np.mean([r['nfalse'] for r in allw]):.2f} / {np.mean([r['nnear'] for r in allw]):.2f} |")
        for nm, Ls in (('synT found', sT), ('full-frame recall', tv)):
            bd = collections.defaultdict(list)
            for r in Ls: bd[bins(r['dist'])].append(r['found'])
            out.append(f"| {nm} by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | " + ' / '.join(f"{sum(bd[b])}/{len(bd[b])}" for b in ('<0.6', '0.6-1.5', '1.5-3', '>3')) + ' |')
        held = [r for r in sT if r['tag'].endswith('233')]
        out.append(f"| synT found, s233 only | {len(held)} | {pr([r['found'] for r in held]):.0f} % |")
        out += ['']
        summ[W] = dict(synT=pr([r['found'] for r in sT]), synS=pr([r['pt_move'] for r in sS]), wrongall=pr([r['cand_move'] for r in wrongall]), nopf=float(np.mean([r['nfalse'] for r in nop])), nopw=pr([r['nfalse'] > 0 for r in nop]),
                       rec=pr([r['found'] for r in tv]), fpw=float(np.mean([r['nfalse'] for r in allw])))
    io = np.array(iou_hit); ia = np.array(iou_all)
    out += ['## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)', '', '| metric | value |', '|---|---|']
    out.append(f"| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n={len(io)}: median / p10 / min | {np.median(io):.3f} / {np.percentile(io, 10):.3f} / {io.min():.3f} |")
    out.append(f"| same, misses counted as IoU 0 (n={len(ia)}): median / p10 | {np.median(ia):.3f} / {np.percentile(ia, 10):.3f} |")
    out.append(f"| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | {stillflag[0]}/{stillflag[1]} |")
    sd = [r for r in seg_rows if r['detected']]; sv = [r for r in sd if r['onset_valid']]
    out.append(f"| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | {len(seg_rows)} / {len(sd)} |")
    if sv:
        se = np.array([r['start_err'] for r in sv]); out.append(f"| start error (detected first hit - truth onset, frames; segments with a real onset, n={len(sv)}): median / p10 / p90 / within +-3 | {np.median(se):.0f} / {np.percentile(se, 10):.0f} / {np.percentile(se, 90):.0f} / {np.mean(np.abs(se) <= 3) * 100:.0f} % |")
    sp_ = [r for r in sd if r['stop_valid']]
    if sp_:
        ee = np.array([r['end_err'] for r in sp_]); out.append(f"| end error (truth last - detected last hit, frames; real stops, n={len(sp_)}): median / p90 | {np.median(ee):.0f} / {np.percentile(ee, 90):.0f} |")
    mm = sum(r['mid_miss'] for r in sd); mn = sum(r['mid_n'] for r in sd)
    out.append(f"| middle-frame misses (visible >= 300 px frames between first and last hit) | {mm}/{mn} ({100 * mm / max(mn, 1):.1f} %), segments with any miss {sum(r['mid_miss'] > 0 for r in sd)}/{len(sd)} |")
    out.append(f"| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | {len(io)}/{len(ia)} ({100 * len(io) / max(len(ia), 1):.1f} %) |")
    out.append(f"| flags before the onset (still target, 4-15 frames before the segment) | {sum(r.get('pre_flag', 0) for r in sd)} frames |")
    out.append('')
    # ---------- absolute bar
    ok_rows = []
    nm_ = [r for r in res if not r['anyvis']]
    p1 = [r['nfalse'] == 0 for r in nm_]
    ok_rows.append(('1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths)', sum(p1), len(p1)))
    ok_rows.append(('1b. no wrong still-target flag (rule 5) (frames)', stillflag[1] - stillflag[0], stillflag[1]))
    ok_rows.append(('2. every visible moving segment found', len(sd), len(seg_rows)))
    if sv: ok_rows.append(('3. start within <= 3 frames of the truth onset', int(np.sum(np.abs(se) <= 3)), len(sv)))
    ok_rows.append(('4. at most 2 frames missed at the stop/end', int(sum(r['end_err'] <= 2 for r in sd)), len(sd)))
    ok_rows.append(('5. 0 misses on middle frames (segments)', int(sum(r['mid_miss'] == 0 for r in sd)), len(sd)))
    ok_rows.append(('6. outline IoU median >= 0.7 (all hit frames)', int(np.median(io) >= 0.7), 1))
    out += ['## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)', '', '| criterion | pass | rate |', '|---|---|---|']
    for nme, k, n in ok_rows: out.append(f"| {nme} | {k}/{n} | {100 * k / max(n, 1):.1f} % |")
    allpass = all(k == n for _, k, n in ok_rows)
    out += ['', f"OVERALL: {'PASS' if allpass else 'FAIL'}", '']
    open(f'{RES}/eval49_{sset}.json', 'w').write(json.dumps(dict(res=res, seg=seg_rows, miss=miss_runs, bar=ok_rows, allpass=allpass), default=str))
    # ---------- worst cases
    def panel(tag, f, regs_color, title):
        clip, FR, chunk_of, truth = per_tag[tag]
        im = cv2.resize(clip.img(f), (360, 640)); rt = im.copy(); ov = rt.copy()
        for oi, p in FR[f]:
            ov[cv2.resize(unpack(p).astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0] = (0, 0, 255)
        rt = cv2.addWeighted(ov, 0.45, rt, 0.55, 0)
        tmh = truth(f)[0]
        for m, col in [(tmh, (0, 255, 0))] + [(unpack(p), (0, 0, 255)) for _, p in FR[f]]:
            cs, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rt, cs, -1, col, 2)
        pan = np.hstack([im, np.full((640, 4, 3), 255, np.uint8), rt])
        cv2.putText(pan, title, (6, 24), 0, 0.6, (255, 255, 255), 2)
        cv2.putText(pan, 'red = detected  green = truth', (370, 628), 0, 0.5, (255, 255, 255), 1)
        pan = cv2.resize(pan, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return pan
    def save(img, name):
        p = f'{DRAW}/{name}.png'; k = 2
        while os.path.exists(p): p = f'{DRAW}/{name}_v{k}.png'; k += 1
        cv2.imwrite(p, img); return p
    def video(tag, fa, fb, name):
        """1 s before .. 1 s after the error run, 15 fps, H.264; left original | right filled detection red + truth outline green + text"""
        clip, FR, chunk_of, truth = per_tag[tag]; T = clip.T; Z = clip.Z
        g0 = int(np.searchsorted(T, T[fa] - 1.0)); g1 = min(len(T) - 1, int(np.searchsorted(T, T[fb] + 1.0)))
        path = f'{DRAW}/{name}.mp4'; k = 2
        while os.path.exists(path): path = f'{DRAW}/{name}_v{k}.mp4'; k += 1
        tmp = f'{DRAW}/_tmp_{name}'; os.makedirs(tmp, exist_ok=True)
        for i, f in enumerate(range(g0, g1 + 1)):
            im = cv2.resize(clip.img(f), (360, 640)); rt = im.copy(); ov = rt.copy(); regs = [unpack(p) for _, p in FR.get(f, [])]
            for m in regs: ov[cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0] = (0, 0, 255)
            rt = cv2.addWeighted(ov, 0.45, rt, 0.55, 0)
            for m, col in [(truth(f)[0], (0, 255, 0))] + [(m, (0, 0, 255)) for m in regs]:
                cs, _ = cv2.findContours(cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(rt, cs, -1, col, 2)
            sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f])
            ts = ('truth: MOVING %.2f m/s' % sp if sp > 0.1 else 'truth: still' if sp < 0.05 else 'truth: slow %.2f m/s' % sp) + ('' if npx >= 40 else ' (not visible)')
            ds = 'detector: no output (outside chunk)' if f not in FR else ('detector: MOVER' if regs else 'detector: nothing')
            pan = np.hstack([im, np.full((640, 4, 3), 255, np.uint8), rt])
            cv2.putText(pan, f't {T[f]:.2f} s  {ts}  |  {ds}', (6, 22), 0, 0.5, (255, 255, 255), 2)
            cv2.putText(pan, 'left original | right: red = detected (filled), green = truth', (6, 630), 0, 0.45, (255, 255, 255), 1)
            cv2.imwrite(f'{tmp}/{i:05d}.png', pan)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '15', '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', '-crf', '20', path], check=True)
        for x in os.listdir(tmp): os.remove(f'{tmp}/{x}')
        os.rmdir(tmp)
        pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,codec_tag_string,nb_frames,r_frame_rate', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()
        dec = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'null', '-'], capture_output=True, text=True)
        return f"{path} ({pr}; {'decode ok' if dec.returncode == 0 and not dec.stderr.strip() else 'DECODE ERROR'})"
    out += ['## all still-target flags (clusters, up to 5; video 1 s before .. 1 s after)', '']
    cl = []
    for tag, f in sorted(set(still_ev)):
        if cl and cl[-1][0] == tag and f - cl[-1][-1] <= 5: cl[-1].append(f)
        else: cl.append([tag, f])
    for i, c in enumerate(sorted(cl, key=lambda c: -(len(c) - 1))[:5]):
        tag, fs = c[0], c[1:]; T = per_tag[tag][0].T; fm = fs[len(fs) // 2]
        p = save(panel(tag, fm, None, f'STILL FLAG {tag[-4:]} t {T[fm]:.2f} s'), f'{sset}_still{i + 1}_{tag}_f{fm}')
        p = p + ' ; video ' + video(tag, fs[0], fs[-1], f'v{sset}_still{i + 1}_{tag}_f{fm}')
        out.append(f"{i + 1}. {tag} t {T[fs[0]]:.2f}-{T[fs[-1]]:.2f} s (frames {fs[0]}-{fs[-1]}, {len(fs)} frames): {p}")
    out += ['']
    out += [f'## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled)', '']
    fl = sorted(false_ev.items(), key=lambda kv: (-len(kv[1]), -max(a for _, a in kv[1])))[:5]
    for i, ((tag, ch, oi), lst) in enumerate(fl):
        T = per_tag[tag][0].T; fb = max(lst, key=lambda x: x[1])[0]; fs = sorted(f for f, _ in lst)
        p = save(panel(tag, fb, None, f'FALSE {tag[-4:]} t {T[fb]:.2f} s'), f'{sset}_false{i + 1}_{tag}_f{fb}_t{T[fb]:.1f}')
        p = p + ' ; video ' + video(tag, fs[0], fs[-1], f'v{sset}_false{i + 1}_{tag}_f{fb}')
        out.append(f"{i + 1}. {tag} object {oi} (chunk {ch[0]}-{ch[1]}): {len(fs)} false frames, t {T[fs[0]]:.2f}-{T[fs[-1]]:.2f} s (frames {fs[0]}-{fs[-1]}), drawn t {T[fb]:.2f} s: {p}")
    out += ['', f'## worst {NW} misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit)', '']
    mr = sorted(miss_runs, key=lambda x: -x[3])[:NW]
    for i, (tag, a, b, n) in enumerate(mr):
        clip, FR, _, truth = per_tag[tag]; T = clip.T; fm = (a + b) // 2
        p = save(panel(tag, fm, None, f'MISS {tag[-4:]} t {T[fm]:.2f} s'), f'{sset}_miss{i + 1}_{tag}_f{fm}_t{T[fm]:.1f}')
        p = p + ' ; video ' + video(tag, a, b, f'v{sset}_miss{i + 1}_{tag}_f{fm}')
        out.append(f"{i + 1}. {tag} t {T[a]:.2f}-{T[b]:.2f} s (frames {a}-{b}, {n} frames, mask {int(clip.Z['npx'][fm])} px, speed {clip.Z['tspeed'][fm]:.2f} m/s), drawn t {T[fm]:.2f} s: {p}")
    open(f'{RES}/eval49_{sset}.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))

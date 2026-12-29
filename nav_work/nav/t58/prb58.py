"""t58/prb57.py NAME VAR [VAR ...]: probe scoring (post51 per-frame rules as t53p/prb53: false = outline < 10 % on truth+8 px, hit = >= 30 % /
75 px on truth+4 px, spill = lk51.leak_blobs >= 30 px outside truth+3 px) of the variant chunk outputs t58/out/sets/NAME/VAR on the probe
windows, against T53n (t53d eval chunks, same chunks). Also whole-chunk totals and moving segments (truth runs) found by T53n but lost by VAR.
Writes res/probe_NAME.md, per-frame logs logs/prb_NAME_VAR.txt. Read-only on t53d."""
import sys, glob, pickle, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t58')
import numpy as np, cv2
import ref46 as M, ref47 as Q, clip51 as CL, eval53 as E, render44 as R4, lk51 as LK
import truth58 as TRU; TRU.patch(M)
import minor58 as MN
N = M.N; D = f'{N}/t58'
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
REF = {'t42v_l_s217': 'tune', 't42v_l_s218': 'tune', 't42v_l_s233': 'seen233', 't54a_l_s270': 'clean54', 't54b_l_s271': 'clean54'}
WIN = [('t42v_l_s217', 155, 165, 'spill A-lead'), ('t42v_l_s233', 2558, 2573, 'spill A-lead'), ('t42v_l_s233', 7188, 7202, 'spill A-lead'),
       ('t42v_l_s233', 7392, 7406, 'spill A-border'), ('t42v_l_s233', 10348, 10357, 'spill A-border'), ('t54a_l_s270', 5743, 5759, 'spill A-border (seed)'),
       ('t54a_l_s270', 6856, 6868, 'spill A-thin'), ('t54b_l_s271', 1557, 1564, 'spill B/T'), ('t54b_l_s271', 2009, 2015, 'spill B'),
       ('t54b_l_s271', 5456, 5462, 'spill B'), ('t54b_l_s271', 8772, 8830, 'spill B'), ('t42v_l_s233', 2280, 2380, 'MUST-PASS rug/spin'),
       ('t42v_l_s217', 3925, 3965, 'fast turn'), ('t42v_l_s218', 2612, 2678, 'user clip t170-174'), ('t42v_l_s217', 8826, 8880, 'curtain'),
       ('t42v_l_s233', 9625, 9645, 'leftover false'), ('t54b_l_s271', 528, 542, 'spill T'), ('t54b_l_s271', 2120, 2128, 'spill C'),
       ('t54b_l_s271', 7150, 7160, 'spill new'), ('t42v_l_s217', 7540, 7557, 'V1w+V2 lost segment')]
def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def load(cdir, tag):
    FR = {}
    for fn in sorted(glob.glob(f'{cdir}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f in range(c['a'], c['b'] + 1): FR[f] = []
        for f, v in c['frames'].items(): FR[f] = [unpack(p) for oi, p in v]
    return FR
CL_ = {}; TR = {}
def per_frame(tag, FR, frames):
    if tag not in CL_: CL_[tag] = (M.Clip(tag), TRU.seg(tag))
    clip, S = CL_[tag]; Z = clip.Z; out = {}
    for f in frames:
        if CL.clipped(tag, f) or f not in FR or not S['pok'][f]: continue
        if (tag, f) not in TR: TR[(tag, f)] = LK.truth_half(S, Z, f, R4)
        tmh = TR[(tag, f)]; d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
        sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); regs = FR[f]; bl = LK.leak_blobs(regs, tmh); hit = False; fl = False; bi = 0.0
        for m in regs:
            ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
            if i16 < 0.1 * ar: fl = True
            elif (i8 >= 0.3 * ar or i8 >= 75) and npx >= 40: hit = True; bi = max(bi, Q.iou(m, tmh))
        kd, _ = MN.frame_kind(clip.img(f), bl, tmh) if bl else (None, [])
        out[f] = dict(mov=npx >= 40 and sp > 0.1, hit=hit, false=fl, spill=len(bl), smaj=int(kd == 'major'), smin=int(kd == 'minor'), spx=sum(b[0] for b in bl), iou=bi, det=int(sum(m.sum() for m in regs)))
    return out
def summ(R):
    mv = [r for r in R.values() if r['mov']]; io = [r['iou'] for r in mv if r['hit']]
    return dict(n=len(R), false=sum(r['false'] for r in R.values()), spill=sum(r['spill'] > 0 for r in R.values()), smaj=sum(r['smaj'] for r in R.values()), smin=sum(r['smin'] for r in R.values()), spx=sum(r['spx'] for r in R.values()),
                mov=len(mv), found=sum(r['hit'] for r in mv), iou=float(np.median(io)) if io else 0.0)
def segs(R):
    fs = sorted(f for f, r in R.items() if r['mov']); out = []; cur = []
    for f in fs:
        if cur and f - cur[-1] > 3: out.append(cur); cur = []
        cur.append(f)
    if cur: out.append(cur)
    return [s for s in out if len(s) >= 3]
def main(name, vars_):
    cols = ['T53n'] + vars_; L = [f'# probe {name}: ' + ' | '.join(cols), '', 'per window: false frames / spill frames [major M, minor m] (spill px) / found of moving / IoU med (fixed truth unless TRUTH=old)', '',
                                  '| window | kind | ' + ' | '.join(cols) + ' |', '|---|---|' + '---|' * len(cols)]
    tot = {c: dict(n=0, false=0, spill=0, smaj=0, smin=0, spx=0, mov=0, found=0, ious=[]) for c in cols}; lost = {c: [] for c in vars_}; lost0 = {c: [] for c in vars_[1:]}; plog = {c: [] for c in cols}
    tags = sorted(set(w[0] for w in WIN))
    for tag in tags:
        src = {'T53n': f'{N}/t53d/out/sets/{REF[tag]}/T53n'}; src.update({v: f'{D}/out/sets/{name}/{v}' for v in vars_})
        mine = sorted(set(int(os.path.basename(p).split('_')[3]) for p in glob.glob(f'{D}/out/sets/{name}/{vars_[0]}/{tag}_*.pkl')))
        FRs = {c: load(src[c], tag) for c in cols}
        allf = sorted(f for f in FRs[vars_[0]])
        PF = {c: per_frame(tag, FRs[c], allf) for c in cols}
        for c in cols:
            s = summ(PF[c]); t = tot[c]
            for k in ('n', 'false', 'spill', 'smaj', 'smin', 'spx', 'mov', 'found'): t[k] += s[k]
            t['ious'] += [r['iou'] for r in PF[c].values() if r['mov'] and r['hit']]
            plog[c] += [f"{tag[-4:]} {f} mov {int(r['mov'])} hit {int(r['hit'])} false {int(r['false'])} spill {r['spill']} spx {r['spx']} iou {r['iou']:.2f} det {r['det']}" for f, r in sorted(PF[c].items())]
        for sg in segs(PF[vars_[0]]):
            if any(PF[vars_[0]][f]['hit'] for f in sg):
                for v in vars_[1:]:
                    if not any(PF[v].get(f, {}).get('hit') for f in sg): lost0[v].append(f'{tag[-4:]} {sg[0]}-{sg[-1]}')
        for sg in segs(PF['T53n']):
            if any(PF['T53n'][f]['hit'] for f in sg):
                for v in vars_:
                    if not any(PF[v].get(f, {}).get('hit') for f in sg): lost[v].append(f'{tag[-4:]} {sg[0]}-{sg[-1]}')
        for (tg, a, b, kind) in WIN:
            if tg != tag: continue
            cells = []
            for c in cols:
                s = summ({f: r for f, r in PF[c].items() if a <= f <= b})
                cells.append(f"{s['false']} / {s['spill']} [{s['smaj']}M {s['smin']}m] ({s['spx']}) / {s['found']}/{s['mov']} / {s['iou']:.2f}")
            L.append(f'| {tag[-4:]} {a}-{b} | {kind} | ' + ' | '.join(cells) + ' |')
    L += ['', '## whole probe chunks', '', '| metric | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]
    for k in ('n', 'false', 'spill', 'smaj', 'smin', 'spx', 'mov', 'found'): L.append(f'| {k} | ' + ' | '.join(str(tot[c][k]) for c in cols) + ' |')
    L.append('| found % | ' + ' | '.join(f"{100 * tot[c]['found'] / max(tot[c]['mov'], 1):.1f}" for c in cols) + ' |')
    L.append('| IoU med | ' + ' | '.join(f"{np.median(tot[c]['ious']) if tot[c]['ious'] else 0:.3f}" for c in cols) + ' |')
    L.append(f'| segments lost vs {vars_[0]} | - | - | ' + ' | '.join(f"{len(lost0[v])} {lost0[v][:8]}" for v in vars_[1:]) + ' |')
    L.append('| segments lost vs T53n | - | ' + ' | '.join(f"{len(lost[v])} {lost[v][:8]}" for v in vars_) + ' |')
    open(f'{D}/res/probe_{name}{TRU.SUF}.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    for c in cols: open(f'{D}/logs/prb_{name}_{c.replace("+", "_")}{TRU.SUF}.txt', 'w').write('\n'.join(plog[c]) + '\n')
if __name__ == '__main__': main(sys.argv[1], sys.argv[2:])

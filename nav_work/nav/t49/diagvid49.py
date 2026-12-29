"""t49/diagvid49.py SET (tune|held): frame-by-frame cause diagnosis of every T48 error video (t48/draw/eval) with the T48 FROZEN detector
(eval48: TRAJ2 + TNONE + BIGZONE, OKN 0). Held-out cases are run only after T49 is frozen (diagnosis of T48, never used for tuning).
Output: out/vid/<name>.pkl + printed compact per-case summary."""
import sys, os, glob, pickle, json
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, core49 as C, diag49 as G
import render44 as R4
R8.X.update(dict(TRAJ2=1, TNONE=1, BIGZONE=1)); C.CX['CHAIN'] = 0
N = M.N; E48 = f'{N}/t48/out/eval48'; OUT = f'{N}/t49/out/vid'
CASES = dict(tune=[('vtune_false1_t42v_l_s217_f2796', 't42v_l_s217', 2796, 2800, 'false'),
                   ('vtune_still_t42v_l_s217_f8850', 't42v_l_s217', 8850, 8850, 'still'),
                   ('vtune_still_t42v_l_s218_f6833', 't42v_l_s218', 6833, 6833, 'still'),
                   ('vtune_miss1_t42v_l_s217_f3954', 't42v_l_s217', 3945, 3964, 'miss'),
                   ('vtune_miss2_t42v_l_s217_f340', 't42v_l_s217', 332, 349, 'miss'),
                   ('vtune_miss3_t42v_l_s217_f7307', 't42v_l_s217', 7299, 7316, 'miss')],
             held=[('vheld_still_t42v_l_s233_f6843', 't42v_l_s233', 6843, 6843, 'still'),
                   ('vheld_miss1_t42v_l_s233_f2001', 't42v_l_s233', 1984, 2019, 'miss'),
                   ('vheld_miss2_t42v_l_s233_f8926', 't42v_l_s233', 8911, 8942, 'miss'),
                   ('vheld_miss3_t42v_l_s233_f2320', 't42v_l_s233', 2309, 2331, 'miss'),
                   ('vheld_miss4_t42v_l_s233_f9718', 't42v_l_s233', 9709, 9728, 'miss'),
                   ('vheld_miss5_t42v_l_s233_f2029', 't42v_l_s233', 2021, 2038, 'miss')])
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)


def unpack(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)


def Fof(clip, f):
    return C.build_F(clip, f, None, False)


def body_tests(F, body):
    ok, bf, ws, ex = R8.verify(F, body)
    wins = {f['win'][1]: dict(z=round(f['z'], 1), g=round(f['g'], 1), grel=round(f['grel'], 1), agree=round(f['agree'], 2), dirr=round(f['dirr'], 2), ok=f['ok']) for f in ws}
    tj = ex['traj']
    return dict(strict=ex['strict'], ok=ok, wins=wins, vote=ex['vote'],
                traj=None if tj is None else dict(g=round(tj['g'], 1), r2=round(tj['r2'], 2), cos=round(tj['cos'], 2), ok=tj['ok']))


def where(m, tm):
    ys, xs = np.nonzero(m); bm = M.P['BM'] + 2
    return dict(area=int(m.sum()), cx=int(xs.mean()), cy=int(ys.mean()), on_truth=round(float((m & tm).sum() / max(m.sum(), 1)), 2),
                border=bool(ys.min() < bm or xs.min() < bm or ys.max() >= M.H - bm or xs.max() >= M.W - bm))


def main(sset):
    os.makedirs(OUT, exist_ok=True)
    for name, tag, fa, fb, kind in CASES[sset]:
        clip = M.Clip(tag); Z = clip.Z; S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
        def truth(f):
            tm = R4.mask_of(S, f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
            return cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
        res = dict(name=name, tag=tag, kind=kind, fa=fa, fb=fb)
        if kind == 'miss':
            res['rows'] = []
            for f in range(fa, fb + 1):
                r = G.frame_diag(clip, f, S)
                for b in r['bodies']:
                    if isinstance(b.get('body'), np.ndarray): b['ser'] = None
                res['rows'].append(r)
        else:
            c = [pickle.load(open(fn, 'rb')) for fn in glob.glob(f'{E48}/{tag}_*.pkl')]
            c = [x for x in c if x['a'] <= fa <= x['b']][0]
            tl = []
            for f in range(max(c['a'], fa - 20), min(c['b'], fb + 8) + 1):
                tm = truth(f); d8 = cv2.dilate(tm.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tm.astype(np.uint8), K17) > 0
                ob = []
                for oi, p in c['frames'].get(f, []):
                    m = unpack(p); h, fl = G.classify(m, d8, d16); ob.append((oi, h, fl, where(m, tm)))
                tl.append(dict(f=f, t=float(clip.T[f]), sp=float(Z['tspeed'][f]), npx=int(Z['npx'][f]), obj=ob))
            res['timeline'] = tl
            flagged = set(oi for oi, _ in c['frames'].get(fa, []))
            res['objs'] = {oi: c['objs'][oi] for oi in flagged}
            # seed frames: the strict bodies that created the flagged object(s), with every sub-test value
            seeds = {}
            for oi in flagged:
                ref = unpack(dict(c['frames'][fa])[oi])
                for f in c['objs'][oi]['seeds']:
                    F = Fof(clip, f); bl, lab, edge = R8.frame_bodies(F); tm = truth(f)
                    st = [b for b in bl if b['strict']]
                    if not st: continue
                    w = cv2.warpPerspective(ref.astype(np.uint8), M.KH @ clip.rel(fa, f)[0] @ np.linalg.inv(M.KH), (M.W, M.H), flags=cv2.INTER_NEAREST) > 0
                    b = max(st, key=lambda b: (b['body'] & cv2.dilate(w.astype(np.uint8), K17).astype(bool)).sum())
                    seeds[(oi, f)] = dict(t=float(clip.T[f]), sp=float(Z['tspeed'][f]), where=where(b['body'], tm), tests=body_tests(F, b['body']),
                                          tmask=int(tm.sum()), mask=np.packbits(b['body']))
            res['seeds'] = seeds
            # stop test on the carried outputs at the flagged frames (why the segment did not end)
            stops = {}
            for f in range(fa - 6, fb + 1):
                if f not in c['frames']: continue
                F = None
                for oi, p in c['frames'][f]:
                    if oi not in flagged: continue
                    F = F or Fof(clip, f); bm = Q.body_motion(F, unpack(p), -16, 16)
                    if bm: stops[(oi, f)] = dict(g=round(bm['g'], 2), gse=round(bm['gse'], 2), grel=round(bm['grel'], 2), sp=float(Z['tspeed'][f]),
                                                 still=bool(bm['g'] + 2 * bm['gse'] < M.P['D0'] and bm['grel'] + 2 * bm['gse'] < M.P['D0']))
            res['stops'] = stops
        pickle.dump(res, open(f'{OUT}/{name}.pkl', 'wb'))
        print('CASE', name, kind, flush=True)
        if kind == 'miss':
            for r in res['rows']:
                bs = [b for b in r['bodies'] if isinstance(b.get('body'), np.ndarray)]
                print(f"  f{r['f']} d{r['dist']:.2f} npx{r['npx']} touch{int(r['touch'])} tex{r['tex']} vS{r['vshort']:.2f} vL{r['vlong']:.2f} mv{r['mv']} seeds{r['nseed']} bodies{len(bs)} " +
                      ' | '.join(f"iou{b['iou']:.2f} {'STRICT' if b['strict'] else ','.join(b['why'][:5])} v{b['vote']['w']}/{b['vote']['a']} tj{None if b['traj'] is None else (round(b['traj']['r2'], 2), round(b['traj']['cos'], 2))} w{[(h, round(z, 1), round(g, 1), round(gr, 1)) for h, z, g, gr, _, _ in b['wins']]}" for b in bs[:2]))
        else:
            for t in res['timeline']: print(f"  f{t['f']} t{t['t']:.2f} sp{t['sp']:.2f} npx{t['npx']} {t['obj']}")
            for k, v in res['seeds'].items(): print('  SEED', k, {a: b for a, b in v.items() if a != 'mask'})
            for k, v in res['stops'].items(): print('  STOP', k, v)


if __name__ == '__main__':
    main(sys.argv[1])

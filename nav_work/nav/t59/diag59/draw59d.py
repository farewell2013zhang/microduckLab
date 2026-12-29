"""t59/diag59/draw59d.py A|B: diagnostic panels from t59/diag59/out/TAG.diag.pkl. Every panel: green = truth, magenta outline + hatch =
final NEW output (never red). Case A (ball miss): original | stage 1 seed px as coded (free rhythm gain) + seed regions / bodies |
the same per-pixel test with the gain fixed to 0 | con53 contradiction (W2b: contradicts under both rotation models) / consistent px.
Case B (box spill): original | output + spill | colour zone of the mover + carried (warped) mask | con53 px + W1-style classify of the
spill sub-region + temporal check. Key frames as PNG, the whole range as one H.264 video (4 fps)."""
import sys, os, pickle, json, subprocess, shutil
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; DG = f'{D}/diag59'; OD = f'{DG}/draw'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/t58'); sys.path.append(D)
import ref46 as M, render44 as R4, lk51 as LK, truth59 as TR, con53 as CN
case = sys.argv[1]
CFG = dict(A=('vs59rea_room_wood_ball_s310', 55, 105, [60, 66, 69, 83, 100], None), B=('vs59rea_boxes_tile_cardboard_s321', 44, 82, [52, 54, 55, 60, 63, 64, 67], 1))
tag, F0, F1, KEYS, OBJ = CFG[case]
R = pickle.load(open(f'{DG}/out/{tag}.diag.pkl', 'rb')); S0 = TR.seg(tag); Z = dict(npx=S0['npx'])
KF = np.array(json.load(open(f'{D}/vsim/K/{tag}.json'))['K'], float); KH = KF.copy(); KH[:2] /= 2; KH[0, 2] = (KF[0, 2] + .5) / 2 - .5; KH[1, 2] = (KF[1, 2] + .5) / 2 - .5
Zp = np.load(f'{D}/root/diag45/out/{tag}.pose45.npz')
def img(f): return cv2.resize(cv2.imread(f'{D}/root/t53/runs/{tag}_frames/{f:06d}.jpg'), (M.W, M.H), interpolation=cv2.INTER_AREA)
MAG = (255, 0, 255); GRN = (0, 255, 0); YEL = (0, 255, 255); ORG = (0, 140, 255); BLU = (255, 120, 0); WHT = (255, 255, 255); CYA = (255, 255, 0)
SC = 2; HH, WW = M.H * SC, M.W * SC
hm = LK.hatch((HH, WW))
def up(m): return cv2.resize(m.astype(np.uint8), (WW, HH), interpolation=cv2.INTER_NEAREST) > 0
def contour(im, m, col, th=2):
    cs, _ = cv2.findContours(up(m).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, col, th)
def dots(im, m, col):
    ys, xs = np.nonzero(m)
    for y, x in zip(ys, xs): cv2.rectangle(im, (x * SC, y * SC), (x * SC + 1, y * SC + 1), col, -1)
def base(f): return cv2.resize(img(f), (WW, HH), interpolation=cv2.INTER_LINEAR)
def text(im, lines, y0=18, col=WHT):
    for i, s in enumerate(lines):
        cv2.putText(im, s, (4, y0 + 16 * i), 0, 0.42, (0, 0, 0), 3); cv2.putText(im, s, (4, y0 + 16 * i), 0, 0.42, col, 1)
def legend(im, s):
    cv2.rectangle(im, (0, HH - 34), (WW, HH), (0, 0, 0), -1)
    for i, t in enumerate(s): cv2.putText(im, t, (4, HH - 20 + 14 * i), 0, 0.36, WHT, 1)
def output(f):
    return [o['track'][f] for o in R['res'].values() if f in o['track'] and o['start'] <= f <= o['end']]
def draw_out(im, f):
    for m in output(f):
        u = up(m); im[u & hm] = MAG; contour(im, m, MAG, 3)
def truth(f): return LK.truth_half(S0, Z, f, R4)
def zfix(f):
    """ref46.fit_pixels with the rhythm gain fixed to 0 on the stored full-frame series (heavy frames only)"""
    Fr = R['F'][f]
    if 'roi' not in Fr: return None
    r = Fr['roi']; Dd = r['D'].astype(np.float32); V = r['V']; FM = r['FM'].astype(np.float32); lag = Fr['lag']; tau = Fr['tau']; sig = Fr['sig']; P = M.P
    best = np.zeros(len(r['ys']), np.float32)
    for (lo, hi) in P['WINS']:
        js = [j for j in range(len(lag)) if lo <= lag[j] <= hi]
        if len(js) < 4: continue
        w = V[js] / ((sig[js] ** 2)[:, None] + (P['REL'] * FM[js]) ** 2); t = tau[js][:, None]; d = Dd[js]
        Stt = (w * t * t).sum(0); b = (w * d * t).sum(0) / np.maximum(Stt, 1e-12); rr = d - b * t
        nv = V[js].sum(0); sc = np.sqrt(np.maximum((w * rr * rr).sum(0) / np.maximum(nv - 2, 1), 1.0))
        z = np.abs(b) / np.maximum(sc / np.sqrt(np.maximum(Stt, 1e-12)), 1e-6); g = np.abs(b) * np.max(np.abs(tau[js]))
        z = np.where((nv >= max(4, len(js) // 2)) & (g >= P['D0']), z, 0); best = np.maximum(best, z)
    m = np.zeros((M.H, M.W), bool); m[r['ys'], r['xs']] = best >= P['Z0']; return m & Fr['tex']
def conmap(f):
    c = R['maps'][f]['con'].copy()
    if f in R['maps2']: c &= R['maps2'][f]['con']
    return c, R['maps'][f]['cons']
K5 = np.ones((5, 5), np.uint8); K7 = np.ones((7, 7), np.uint8)

def panels_A(f):
    tm = truth(f); td = cv2.dilate(tm.astype(np.uint8), K5) > 0; Fr = R['F'][f]; ys, xs = np.nonzero(tm); cy = ys.mean() if len(ys) else 0
    p0 = base(f); text(p0, [f'A {tag[8:]} f{f} t{R["T"][f]:.2f}', f'truth speed {R["tspeed"][f]:.2f} m/s', 'NEW output: ' + ('MOVER' if output(f) else 'nothing')])
    draw_out(p0, f); contour(p0, tm, GRN)
    # P1: stage 1 seeds as coded
    p1 = base(f); dots(p1, Fr['mv'], YEL)
    for g in Fr['regs']: contour(p1, g['mask'], WHT, 1)
    for g in Fr['cand']: contour(p1, g['mask'], (160, 160, 160), 1)
    for b in R['bodies'].get(f, []): contour(p1, b['body'], ORG if not b['strict'] else BLU, 2)
    contour(p1, tm, GRN); draw_out(p1, f)
    nmv = int((Fr['mv'] & td).sum()); L = [f'1 seed px (ref46 free gain): {nmv} on ball', f'  need region >= RMIN 10 px (ref46.py:339)']
    fills = [fi for fi in R['fill'].get(f, []) if (fi['seed'] & td).any()]
    for fi in fills[:2]:
        bo = fi['body']; L.append(f'  seed -> fill_body50: ' + ('NO BODY (no zone passes)' if bo is None else f'body {int(bo.sum())} px, {int((bo & td).sum())} on ball'))
    for b in R['bodies'].get(f, []):
        if (b['body'] & td).any():
            t = b['tests'] or {}; failed = [k for k in ('win', 'allwin', 'traj', 'vote', 'k_size') if t.get(k) is False]
            L.append(f'  body {b["area"]}: ' + ('strict' if b['strict'] else 'not strict: ' + ','.join(failed)))
    vt = [bt for bt in R['btest'] if bt['f'] == f and bt['fn'] == 'run' and bt['body'] is not None and (bt['body'] & td).any()]
    for bt in vt[:1]: L.append(f'  contra veto: {bt["info"].get("why")}')
    text(p1, L); legend(p1, ['yellow = seed px z>=5 (as coded), white/grey = seed regions', 'orange = body not strict, blue = strict body'])
    # P2: gain fixed to 0
    p2 = base(f); zf = zfix(f)
    if zf is not None: dots(p2, zf, YEL)
    contour(p2, tm, GRN)
    text(p2, [f'2 same test, rhythm gain a = 0:', f'  {int((zf & td).sum()) if zf is not None else -1} px on ball, {int((zf & ~(cv2.dilate(tm.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)).sum()) if zf is not None else -1} elsewhere',
              '  (free gain absorbs own motion: corr(S,tau)~1)'])
    legend(p2, ['yellow = px z>=5 with a = 0 (not used by NEW)', 'diagnostic only'])
    # P3: con53
    p3 = base(f); con, cons = conmap(f); dots(p3, cons, BLU); dots(p3, con, ORG); contour(p3, tm, GRN)
    ob = td & R['maps'][f]['sel']; lo = ob & (np.arange(M.H)[:, None] > cy)
    far = ~(cv2.dilate(tm.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    text(p3, [f'3 con53 (W2b both rot): ball {int((con & ob).sum())}/{int(ob.sum())} contradict', f'  floor side {int((con & lo).sum())}/{int(lo.sum())}  backdrop side {int((con & ob & ~lo).sum())}/{int((ob & ~lo).sum())}',
              f'  elsewhere {int((con & far).sum())} con px', '  used only to VETO seeds, never to seed'])
    legend(p3, ['orange = contradicts static (con), blue = consistent (cons)', 'untested px not drawn'])
    return [p0, p1, p2, p3]

def warp(m, f, g):
    Rk = Zp['Re'][g].T @ Zp['Re'][f]; Hm = KH @ Rk @ np.linalg.inv(KH)
    return cv2.warpPerspective(m.astype(np.uint8), Hm, (M.W, M.H), flags=cv2.INTER_NEAREST) > 0
def out_o(f):
    o = R['res'][OBJ]; return o['track'][f] if (f in o['track'] and o['start'] <= f <= o['end']) else np.zeros((M.H, M.W), bool)
def classify_sp(f, m, sp, tp):
    mp = R['maps'][f]; Fr = R['F'][f]
    if 'roi' not in mp or sp.sum() < 20: return None
    r = mp['roi']; fr = Fr['roi']; iif = np.full((M.H, M.W), -1); iif[fr['ys'], fr['xs']] = np.arange(len(fr['ys']))
    CM = dict(ys=r['ys'], xs=r['xs'], D=r['D'], tau=r['tau'], V=r['V'], e=r['e'], con=r['con'], cons=r['cons'],
              nx=fr['nx'][iif[r['ys'], r['xs']]].astype(np.float32), ny=fr['ny'][iif[r['ys'], r['xs']]].astype(np.float32))
    ii = np.full((M.H, M.W), -1, np.int32); ii[r['ys'], r['xs']] = np.arange(len(r['ys'])); CM['ii'] = ii
    U = CN._U_of(CM, m)
    res = []
    for a, b in ((sp, tp), (tp, sp)):
        own = (cv2.dilate(a.astype(np.uint8), K5) > 0) & ~(cv2.dilate(b.astype(np.uint8), K7) > 0) & ~CN.border_band()
        res.append(CN.classify(CM, U, own))
    return res

def panels_B(f):
    tm = truth(f); td = cv2.dilate(tm.astype(np.uint8), K7) > 0; o = R['res'][OBJ]; m = out_o(f); sp = m & ~td; tp = m & td
    info = o['info'].get(f, '')
    p0 = base(f); text(p0, [f'B {tag[8:]} f{f} t{R["T"][f]:.2f}', f'truth speed {R["tspeed"][f]:.2f} m/s', 'NEW output: ' + (f'{int(m.sum())} px, spill {int(sp.sum())}' if output(f) else 'nothing')])
    draw_out(p0, f); contour(p0, tm, GRN)
    # P1 output + spill + seeds
    p1 = base(f); draw_out(p1, f); contour(p1, tm, GRN)
    if sp.sum(): contour(p1, sp, CYA, 2)
    for b in R['bodies'].get(f, []):
        if b['strict']: contour(p1, b['body'], BLU, 1)
    st = [b for b in R['bodies'].get(f, []) if b['strict']]
    L = [f'1 obj {OBJ} carry: {info}' if info else f'1 obj {OBJ}: no track', f'  strict seed bodies: {len(st)} ' + str([(b["area"], int((b["body"] & ~td).sum())) for b in st]) + ' (area, spill)']
    if f == 64: L += ['  carry snap 640 px, 629 off truth -> ar 0.30 < AR 0.6', '  LOST (seg53.py:172/185, CEXT=0, CEAR 0.4)']
    if f > 63 and f <= 79: L += ['  seeds 67-71 belong to obj 1 (linked) but', '  obj 1 track ended at 63: no re-anchor -> miss']
    text(p1, L); legend(p1, ['magenta = NEW output, cyan = spill (outside truth dil 3)', 'blue thin = strict seed bodies of this frame'])
    # P2 colour zone + carry
    p2 = base(f); lab = R['lab'].get(f)
    zz, cc = np.unique(lab[tm], return_counts=True); ok_ = zz > 0; zz, cc = zz[ok_], cc[ok_]
    L = ['2 colour zones (ref47.zones, l1 < ZE 6)']
    if len(zz):
        z0 = zz[np.argmax(cc)]; zm = lab == z0; ov = p2.copy(); ov[up(zm)] = (200, 120, 40); p2 = cv2.addWeighted(p2, 0.5, ov, 0.5, 0)
        L.append(f'  mover face zone {int(z0)}: {int((zm & tm).sum())} on truth, {int((zm & ~td).sum())} off truth')
    c = [c for c in R['carry'] if c['g'] == f and c['f'] == f - 1 and c['wm'] is not None]
    if c:
        contour(p2, c[-1]['wm'], WHT, 1); L.append(f'  carry {f-1}->{f}: warped {c[-1]["a_wm"]} -> snap {c[-1]["a_snap"]}')
    contour(p2, tm, GRN); text(p2, L); legend(p2, ['blue fill = colour zone holding most of the mover', 'white = previous output warped by carry'])
    # P3 con53 + classify + temporal
    p3 = base(f); con, cons = conmap(f); dots(p3, cons, BLU); dots(p3, con, ORG); contour(p3, tm, GRN)
    if sp.sum(): contour(p3, sp, CYA, 2)
    L = ['3 static evidence on the spill']
    cl = classify_sp(f, m, sp, tp)
    if cl:
        L += [f'  spill own edges vs object motion U: {cl[0][0].upper()} (inf {cl[0][1]})', f'  mover own edges: {cl[1][0]} (inf {cl[1][1]})',
              '  W1 never asks: spill is inside the LARGEST zone', '  (con53.py:378 skips zmax)']
        for g in (f - 1,):
            mg = out_o(g)
            if mg.any():
                w = warp(sp, f, g); L.append(f'  spill as static -> f{g}: {int((w & ~mg).sum())}/{int(w.sum())} outside f{g} output')
    text(p3, L); legend(p3, ['orange = con (moves beyond parallax), blue = cons (static)', 'cyan = spill'])
    return [p0, p1, p2, p3]

os.makedirs(OD, exist_ok=True)
frames = []
for f in range(F0, F1 + 1):
    ps = panels_A(f) if case == 'A' else panels_B(f)
    sep = np.full((HH, 4, 3), 255, np.uint8); pan = ps[0]
    for p in ps[1:]: pan = np.hstack([pan, sep, p])
    frames.append(pan)
    if f in KEYS:
        p = f'{OD}/diag59_{case}_{tag}_f{f}.png'; cv2.imwrite(p, pan); print('PNG', p)
vid = f'{OD}/diag59_{case}_{tag}_f{F0}-{F1}.mp4'
tmp = f'{OD}/tmp_{case}'; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for i, im in enumerate(frames):
    h, w = im.shape[:2]; im = im[:h - h % 2, :w - w % 2]; cv2.imwrite(f'{tmp}/{i:05d}.png', im)
if os.path.exists(vid): os.remove(vid)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '4', '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', '-crf', '22', vid], check=True)
shutil.rmtree(tmp)
r = subprocess.run(['ffmpeg', '-v', 'error', '-i', vid, '-f', 'null', '-'], capture_output=True, text=True)
print('VIDEO', vid, 'decode errors:', len(r.stderr.strip().splitlines()) if r.stderr.strip() else 0)

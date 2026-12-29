"""t45c/draw45c.py SFX W SPEC... (from t45b/draw45b.py): pictures of selected cases. SPEC = TAG:ci[:name]. Left: original frame at the window end (downscaled),
right: same with followed region outline (cyan start, magenta end), seg truth outline (green), full-frame verified regions (red tiles),
inset: region displacement X(t) (dx red, dy blue, full-res px, after rotation + affine) vs the camera-translation-predicted still
track b + rho Pc(t) (dx orange, dy cyan, thin) with the fitted rho. Out t45c/draw/NAME.jpg"""
import sys, os, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t45')
import render44 as R4
sfx, W = sys.argv[1], sys.argv[2]
for spec in sys.argv[3:]:
    p = spec.split(':'); tag, ci = p[0], int(p[1]); name = p[2] if len(p) > 2 else f'{tag[-4:]}_{ci}'
    r = next(json.loads(l) for l in open(f'{N}/t45c/out/{tag}.g45c{sfx}.jsonl') if json.loads(l)['ci'] == ci)
    rows = r.get('rows') or []
    if not rows: continue
    tW = float(W[1:]) / 10
    rr = [x for x in rows if x['t'] <= tW + 1e-6]; k1 = rr[-1]['k']; k0 = rows[0]['k']
    img = cv2.imread(f'{N}/t34/runs/{tag}_frames/{k1:06d}.jpg'); ov = img.copy()
    S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
    try:
        mk = R4.mask_of(S, k1)
        cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(ov, cs, -1, (0, 255, 0), 2)
    except Exception: pass
    for x, col in ((rows[0], (255, 255, 0)), (rr[-1], (255, 0, 255))):
        if x['cx'] is not None: cv2.circle(ov, (int(x['cx']), int(x['cy'])), max(4, int(np.sqrt(x['area'] / np.pi) * 2)), col, 2)
    for q in (r.get('full') or {}).get('regs', []):
        if q['t'] <= tW + 1e-6: cv2.rectangle(ov, (q['cx'] - 8 * int(np.sqrt(q['nt'])), q['cy'] - 8 * int(np.sqrt(q['nt']))), (q['cx'] + 8 * int(np.sqrt(q['nt'])), q['cy'] + 8 * int(np.sqrt(q['nt']))), (0, 0, 255), 2)
    st = r.get('st', {}).get(W, {}); X = st.get('X'); Pr = st.get('Pr')
    pl = np.full((150, 200, 3), 255, np.uint8)
    if X:
        X = np.array(X)[:, :2]; Pr = np.array(Pr)[:, :2]; xs = np.linspace(10, 190, len(X)); sc = max(2.0, float(np.abs(X).max()), float(np.abs(Pr).max()))
        cv2.line(pl, (10, 75), (190, 75), (180, 180, 180), 1)
        for c, col, cp in ((0, (0, 0, 255), (0, 140, 255)), (1, (255, 0, 0), (255, 200, 0))):
            pts = np.c_[xs, 75 - X[:, c] / sc * 65].astype(np.int32); cv2.polylines(pl, [pts], False, col, 2)
            pts = np.c_[xs, 75 - Pr[:, c] / sc * 65].astype(np.int32); cv2.polylines(pl, [pts], False, cp, 1)
        cv2.putText(pl, f"rho {st.get('rho')}+-{st.get('srho')}", (5, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(pl, f'+-{sc:.1f}px', (5, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    ov[-160:-10, 10:210] = pl
    txt = f"{tag[-4:]} c{ci} {r.get('kind')} {r.get('lab')} {W}={r['dec'].get(W)} At {st.get('At')} zt {st.get('zt')} se {st.get('se')} thr {st.get('thr')} res {st.get('res')} {st.get('why','')}"
    out = np.hstack([img, ov]); out = cv2.resize(out, (out.shape[1] // 2 * 1, out.shape[0] // 2 * 1), interpolation=cv2.INTER_AREA)
    out = np.vstack([np.full((24, out.shape[1], 3), 255, np.uint8), out]); cv2.putText(out, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
    cv2.imwrite(f'{N}/t45c/draw/{name}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 85])
print('drawn', len(sys.argv) - 3)

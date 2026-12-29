"""t45d/draw45d.py SFX W SPEC.. (SPEC = TAG:CI:NAME): picture per case -> draw/NAME.jpg.
Left: original frame at the window start (case point, truth outline yellow). Right: last hold frame of the window: candidate region at
the hold start (green) and now (red), truth outline (yellow), verified full-frame movers (magenta = on candidate, blue = elsewhere);
inset: X(t) of each hold (red x, blue y; grid 5 px), text: verdict, hold stats."""
import sys, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44')
import render44 as R4
SFX, W = sys.argv[1], sys.argv[2]; tW = float(W[1:]) / 10
cache = {}
for spec in sys.argv[3:]:
    tag, ci, name = spec.split(':', 2); ci = int(ci)
    if tag not in cache:
        cache[tag] = ({json.loads(l)['ci']: json.loads(l) for l in open(f'{N}/t45d/out/{tag}.g45d{SFX}.jsonl')}, dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz')),
                      {json.loads(l)['ci']: json.loads(l) for l in open(f'{N}/diag45/out/{tag}.look45.jsonl')})
    R, S, LK = cache[tag]; r = R[ci]; rows = r.get('rows') or []
    if not rows: continue
    rk = {x['k']: x for x in rows}; ws = r['ws']
    hl = [x for x in rows if x['st'] and x['t'] <= r['hw'][W]['tl'] + 1e-6] or rows
    last = hl[-1]; s0 = next((x for x in rows if x['st']), rows[0])
    img = lambda k: cv2.imread(f'{N}/t34/runs/{tag}_frames/{k:06d}.jpg')

    def truth(im, k):
        if S['npx'][k] > 0 and S['pok'][k]:
            m = R4.mask_of(S, k).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
    a = img(ws); truth(a, ws)
    pt = {x['k']: x for x in LK.get(ci, {}).get('rows', [])}.get(ws)
    if pt: cv2.circle(a, (int(pt['u']), int(pt['v'])), max(4, int(pt['r'])), (0, 0, 255), 2)
    b = img(last['k']); truth(b, last['k'])
    for x, col in ((s0, (0, 200, 0)), (last, (0, 0, 255))):
        if x.get('poly'): cv2.polylines(b, [np.array(x['poly'], np.int32)], True, col, 2)
    for q in (r.get('full') or {}).get('regs', []):
        if q['t'] <= r['hw'][W]['tl'] + 1e-6: cv2.rectangle(b, (q['cx'] - 8, q['cy'] - 8), (q['cx'] + 8, q['cy'] + 8), (255, 0, 255) if q['cand'] else (255, 0, 0), 1)
    ins = np.full((150, 360, 3), 255, np.uint8)
    sts = r['st'][W]; allx = [v for s in sts for p in s.get('X', []) for v in p] or [0]; sc = 60 / max(5, max(abs(v) for v in allx))
    for y in range(0, 150, max(3, int(5 * sc))): cv2.line(ins, (0, 75 + y), (360, 75 + y), (235, 235, 235), 1); cv2.line(ins, (0, 75 - y), (360, 75 - y), (235, 235, 235), 1)
    x0 = 5
    for s in sts:
        X = s.get('X', []); tt = s.get('tt', [])
        for c, col in ((0, (0, 0, 255)), (1, (255, 0, 0))):
            pts = np.array([[x0 + int(t * 300), int(75 - X[j][c] * sc)] for j, t in enumerate(tt)], np.int32)
            if len(pts) > 1: cv2.polylines(ins, [pts], False, col, 1)
        x0 += int(300 * (tt[-1] if tt else 0)) + 10
    txt = [f"{tag[-4:]} c{ci} {r['kind']}/{r['lab']} real-still {int(r['real']['still'])} dC {r['real']['dC']}mm dR {r['real']['dR']}deg",
           f"{W}: look {r['dec'][W]} tile {r['tile'][W]} hold {r['hw'][W]['hold_t']}s nseg {r['hw'][W]['nseg']} t_end {r['hw'][W]['tl']}"] + \
          [f"J{s['J']} G{s.get('G')} z{s.get('z')} mon{s.get('mon')} res{s.get('res')} sc{s.get('sc')} {s.get('why', '')}" for s in sts[:3]]
    for j, t in enumerate(txt): cv2.putText(ins, t, (3, 12 + 11 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1)
    a[-150:] = (0.3 * a[-150:]).astype(np.uint8); out = np.hstack([a, b]); out[-150:, 180:540] = ins
    cv2.imwrite(f'{N}/t45d/draw/{name}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 80])

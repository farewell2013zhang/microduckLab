"""t50/lk51.py: shared T50 scoring + drawing helpers.
leak_blobs: user rule (2026-12-19): per frame, detected pixels outside the truth mask dilated by 3 half-res px are FALSE PIXELS; every
8-connected false-pixel blob of >= 30 half-res px is a false flag (a leak of the mover region, or a false mover).
draw: magenta (255,0,255) thick outline + diagonal hatching inside detections, green truth outline, legend (never red: red rug)."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M
K7 = np.ones((7, 7), np.uint8); LEAKMIN = 30
MAG = (255, 0, 255); GRN = (0, 255, 0)


def truth_half(S, Z, f, R4):
    tm = R4.mask_of(S, f) if Z['npx'][f] > 0 else np.zeros((640, 360), bool)
    return cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0


def leak_blobs(regs, tmh):
    """returns list of (area, cx, cy, mask) blobs of false pixels >= LEAKMIN"""
    if not regs: return []
    det = np.zeros((M.H, M.W), bool)
    for m in regs: det |= m
    fp = det & ~(cv2.dilate(tmh.astype(np.uint8), K7) > 0)
    if fp.sum() < LEAKMIN: return []
    n, lab, st, cen = cv2.connectedComponentsWithStats(fp.astype(np.uint8), 8)
    return [(int(st[i, 4]), float(cen[i, 0]), float(cen[i, 1]), lab == i) for i in range(1, n) if st[i, 4] >= LEAKMIN]


def hatch(shape, step=10):
    h, w = shape; yy, xx = np.mgrid[:h, :w]
    return ((xx + yy) % step) < 2


def draw_panel(img_half, regs, tmh, lines, blobs=()):
    """original | result (720 px tall full-res-like panel); regs/tmh half-res masks"""
    im = cv2.resize(img_half, (360, 640), interpolation=cv2.INTER_LINEAR); rt = im.copy(); hm = hatch((640, 360))
    up = lambda m: cv2.resize(m.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST)
    for m in regs:
        u = up(m) > 0; rt[u & hm] = MAG
        cs, _ = cv2.findContours(up(m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, MAG, 3)
    cs, _ = cv2.findContours(up(tmh), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, GRN, 2)
    for b in blobs:
        cs, _ = cv2.findContours(up(b[3]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rt, cs, -1, (255, 255, 0), 2)
    pan = np.hstack([im, np.full((640, 4, 3), 255, np.uint8), rt])
    cv2.putText(pan, 'original', (8, 26), 0, 0.7, (255, 255, 255), 2)
    for i, s in enumerate(lines): cv2.putText(pan, s, (372, 26 + 24 * i), 0, 0.55, (255, 255, 255), 2)
    cv2.rectangle(pan, (364, 600), (724, 640), (0, 0, 0), -1)
    cv2.putText(pan, 'magenta outline+hatch = detected mover', (370, 615), 0, 0.42, (255, 255, 255), 1)
    cv2.putText(pan, 'green = truth   cyan = false-pixel blob', (370, 634), 0, 0.42, (255, 255, 255), 1)
    return pan


def video(frames, path, fps=15):
    import os, subprocess, tempfile
    base, ext = os.path.splitext(path); k = 2
    while os.path.exists(path): path = f'{base}_v{k}{ext}'; k += 1
    tmp = tempfile.mkdtemp(dir=os.path.dirname(path) or '.')
    for i, im in enumerate(frames): cv2.imwrite(f'{tmp}/{i:05d}.png', im)
    subprocess.run(['ffmpeg', '-n', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', '-crf', '20', path], check=True)
    for f in os.listdir(tmp): os.remove(f'{tmp}/{f}')
    os.rmdir(tmp)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,codec_tag_string,nb_frames', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()
    dec = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'null', '-'], capture_output=True, text=True)
    return path, pr, 'decode ok' if dec.returncode == 0 and not dec.stderr.strip() else 'DECODE ERR ' + dec.stderr[:200]

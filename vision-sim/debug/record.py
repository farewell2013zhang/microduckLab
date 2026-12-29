"""Record what CarriedMask shows while any test script runs.
  python debug/record.py OUT.mp4 "0:what happens|21:what happens next|..." script.py [args...]
Magenta = what it claims as the target; yellow line = its outline guess (also while not claimed).
The caption is a timeline: from frame N on, show that text."""
import runpy, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import cv2, numpy as np
import carried_mask as C

out, caption, script, args = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
timeline = sorted((int(p.split(':', 1)[0]), p.split(':', 1)[1]) for p in caption.split('|'))
say = lambda k: [t for start, t in timeline if start <= k][-1]
frames = []
orig = C.CarriedMask.update

def update(self, rgb, H):
    mask = orig(self, rgb, H)
    o = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    o[mask] = (0.35 * o[mask] + 0.65 * np.array([255, 0, 255])).astype(np.uint8)
    pts = self.poly.round().astype(np.int32)
    if self.state in ('seen', 'candidate'):
        # Following something now: solid yellow (claimed or still to be proven).
        cv2.polylines(o, [pts], True, (0, 220, 255), 1)
        if self.state == 'candidate':
            label(o, pts, 'candidate, not claimed', (0, 220, 255))
    else:
        # Not seen: only where it was last seen, kept to look near when it comes back.
        dashed(o, pts, (150, 150, 150))
        label(o, pts, 'last seen', (170, 170, 170))
    top = np.zeros((72, o.shape[1], 3), np.uint8)
    for i, line in enumerate(wrap(f'frame {len(frames)}: ' + say(len(frames)), o.shape[1] - 12, 0.5)[:3]):
        cv2.putText(top, line, (6, 20 + 22 * i), 0, 0.5, (0, 220, 255), 1)
    bottom = np.zeros((44, o.shape[1], 3), np.uint8)
    claimed = 'CLAIMS A TARGET (magenta)' if mask.any() else 'claims nothing'
    cv2.putText(bottom, wrap(f'system: {claimed}   [{self.state}] {self.note}', o.shape[1] - 12, 0.45)[0], (6, 16), 0, 0.45, (255, 255, 255), 1)
    cv2.putText(bottom, 'magenta = target   yellow = followed outline   grey dashed = last seen', (6, 36), 0, 0.45, (180, 180, 180), 1)
    frames.append(np.vstack([top, o, bottom]))
    return mask

def dashed(img, pts, colour, on=4, off=4):
    """A closed polygon drawn as dashes: on/off pixels along its length."""
    loop = np.vstack([pts, pts[:1]]).astype(float)
    for p, q in zip(loop[:-1], loop[1:]):
        n = max(1, int(np.hypot(*(q - p))))
        for i in range(n):
            if (i % (on + off)) < on:
                a, b = p + (q - p) * i / n, p + (q - p) * min(n, i + 1) / n
                cv2.line(img, tuple(a.round().astype(int)), tuple(b.round().astype(int)), colour, 1)


def label(img, pts, text, colour):
    """Write text next to the outline, kept inside the picture."""
    h, w = img.shape[:2]
    x = int(np.clip(pts[:, 0].min(), 2, w - 160))
    y = int(pts[:, 1].max()) + 14
    y = y if y < h - 4 else int(pts[:, 1].min()) - 6
    cv2.putText(img, text, (x, int(np.clip(y, 12, h - 4))), 0, 0.4, colour, 1)


def wrap(text, width, scale):
    """Split text into lines that fit `width` pixels."""
    lines, line = [], ''
    for word in text.split():
        trial = (line + ' ' + word).strip()
        if cv2.getTextSize(trial, 0, scale, 1)[0][0] > width and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


C.CarriedMask.update = update
sys.argv = [script] + args
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(script)))
try:
    runpy.run_path(script, run_name='__main__')
finally:
    if frames:
        h, w = frames[0].shape[:2]
        v = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'avc1'), 4, (w, h))
        for f in frames:
            v.write(cv2.resize(f, (w, h)))
        v.release()
        print('wrote', out, len(frames), 'frames')

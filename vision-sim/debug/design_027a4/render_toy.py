"""Render one scene of the target-layer toy (target_layer_v5) as an H.264 video.

  python debug/design_027a4/render_toy.py SCENE OUT.mp4 "0:caption|frame:caption|..."

Picture: grey floor, objects in their colours. Magenta haze = where the system thinks the hidden
target may be; cyan haze = where it thinks the other green thing (the twin) may be while hidden.
Each green object is labelled with P(it is the target). A magenta box = the system claims it.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import target_layer_v5 as T

COL = {'green': (60, 170, 40), 'blue': (190, 60, 40), 'dark': (30, 30, 30)}  # BGR


def wrap(text, width, scale):
    lines, line = [], ''
    for word in text.split():
        trial = (line + ' ' + word).strip()
        if cv2.getTextSize(trial, 0, scale, 1)[0][0] > width and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


def haze(img, grid, m, colour, size):
    """Draw a hidden-mass grid (object centres, cells of T.CELL px, margin m) as a translucent colour,
    spread over the object's size: where its body may be, not only its centre."""
    pic = cv2.boxFilter(grid.astype(np.float32), -1, (size, size), normalize=False)[m:m + T.H, m:m + T.W]
    if pic.max() <= 0:
        return
    a = np.clip(pic / pic.max(), 0, 1) ** 0.5
    a = cv2.resize(a, (640, 360), interpolation=cv2.INTER_NEAREST)[..., None]
    img[:] = (img * (1 - 0.6 * a) + np.array(colour, np.float32) * 0.6 * a).astype(np.uint8)


def main():
    name, out, caption = sys.argv[1], sys.argv[2], sys.argv[3]
    timeline = sorted((int(p.split(':', 1)[0]), p.split(':', 1)[1]) for p in caption.split('|'))
    scenes = dict(T.SCENES)
    scenes.update(T.load_review_scenes())
    fn, frames, _ = scenes[name]
    at = lambda k: (lambda r: r if isinstance(r, tuple) else (r, (0.0, 0.0)))(fn(k))
    objs0, _ = at(-1)
    target = next(o for o in objs0 if o['kind'] == 'target')
    tl = T.TargetLayer(target['rect'][2] - target['rect'][0])
    tl.start(target, objs0)
    prev = objs0
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'avc1'), 6, (640, 360 + 134))
    for k in range(frames):
        objs, cam = at(k)
        visible = tl.update(objs, prev, cam)
        img = np.full((360, 640, 3), (130, 140, 150), np.uint8)
        for o in sorted(objs, key=lambda o: o['z']):
            x0, y0, x1, y1 = [int(v) for v in o['rect']]
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), COL[o['colour']], -1)
        # the haze is drawn over everything: a hidden thing is usually under a cover
        haze(img, tl.hidden.S + tl.hidden.V.sum(0), tl.hidden.m, (255, 0, 255), tl.hidden.s)
        for t, (hk, colour) in tl.known.items():
            if colour == tl.target_colour:
                haze(img, hk.S + hk.V.sum(0), hk.m, (255, 255, 0), hk.s)
        for oid, o in visible.items():
            if o['colour'] != 'green':
                continue
            tid = tl.track_of[oid]
            x0, y0, x1, y1 = [int(v) for v in o['rect']]
            p = tl.T.get(tid, 0.0)
            truth = 'target' if o['kind'] == 'target' else 'other'
            cv2.putText(img, f'P={p:.3f}', (max(0, x0 - 4), max(12, y0 - 18)), 0, 0.45, (255, 255, 255), 1)
            cv2.putText(img, f'({truth})', (max(0, x0 - 4), max(24, y0 - 5)), 0, 0.4, (220, 220, 220), 1)
            if tl.claimed == tid:
                cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 2, y1 + 2), (255, 0, 255), 2)
        top = np.zeros((80, 640, 3), np.uint8)
        text = [t for s, t in timeline if s <= k][-1]
        for i, line in enumerate(wrap(f'frame {k}: {text}', 628, 0.5)[:3]):
            cv2.putText(top, line, (6, 20 + 22 * i), 0, 0.5, (0, 220, 255), 1)
        bottom = np.zeros((54, 640, 3), np.uint8)
        claimed = f'claims a target' if tl.claimed else 'claims nothing'
        cv2.putText(bottom, f'system: {claimed}   P(target hidden) = {tl.hidden.total():.3f}', (6, 18), 0, 0.45, (255, 255, 255), 1)
        cv2.putText(bottom, 'magenta haze: target may be here   cyan haze: other green box may be here', (6, 36), 0, 0.4, (180, 180, 180), 1)
        cv2.putText(bottom, 'magenta frame: claimed as the target', (6, 48), 0, 0.4, (180, 180, 180), 1)
        writer.write(np.vstack([top, img, bottom]))
        prev = objs
    writer.release()
    print('wrote', out, frames, 'frames')


if __name__ == '__main__':
    main()

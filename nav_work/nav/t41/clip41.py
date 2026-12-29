"""t41/clip41.py OUTDIR TAG F0 F1 NAME: H.264 (avc1) clip, panels original | result (truth green, label red; state text) | cue map
(fg red, amb yellow, light cyan, arrival blue, departure magenta). Writes t41/vid/NAME.mp4 via a temporary name, then checks it plays."""
import sys, os, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t41')
import draw41 as D

outd, tag, f0, f1, name = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
os.makedirs(f'{N}/t41/vid', exist_ok=True); tmp = f'{N}/t41/vid/.{name}.tmp.mp4'; dst = f'{N}/t41/vid/{name}.mp4'
assert not os.path.exists(dst), 'never overwrite'
vw = None; p = f'{N}/t41/vid/.frame.jpg'
for i in range(f0, f1):
    D.frame(outd, tag, i, p); im = cv2.imread(p)
    if vw is None: vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'avc1'), 8, (im.shape[1], im.shape[0]))
    vw.write(im)
vw.release(); os.remove(p); os.rename(tmp, dst)
cap = cv2.VideoCapture(dst); k = 0; ok = True
while ok:
    ok, fr = cap.read(); k += ok
print(dst, 'frames written', f1 - f0, 'read back', k, 'fourcc', int(cv2.VideoCapture(dst).get(cv2.CAP_PROP_FOURCC)).to_bytes(4, 'little'))

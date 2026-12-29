"""t61/video61.py SET DET TAG [A B] = t60/video60.py for t61 (y61 data, t61 outputs), optional frame range A..B. Original: t60/video60.py SET DET TAG : one H.264 (avc1, yuv420p) video of a whole sequence, every frame: original | result (draw60.panel: magenta =
detected, green = truth animal, blue = neutral plants / leaves) at the twin frame rate. Frames without detector output are shown with no
regions. Never overwrites (lk51.video picks a new name). -> draw/SET_DET/video_TAG.mp4; prints path, ffprobe info, decode check."""
import sys, os, glob, pickle
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t61'; R = f'{D}/root'
sys.path.insert(0, f'{N}/t60'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, f'{N}/seg44')
from draw60 import unpack, half, panel
SET, DET, tag = sys.argv[1:4]; A_, B_ = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (None, None); OUT = f"{D}/out/sets/{os.environ.get('CDIR', SET)}/{DET}"
Z = np.load(f'{R}/diag45/out/{tag}.pose45.npz'); T = Z['sim_t']; FR = {}
for fn in sorted(glob.glob(f'{OUT}/{tag}_*.pkl')):
    for f, v in pickle.load(open(fn, 'rb'))['frames'].items(): FR[f] = [p for _, p in v]
os.makedirs(f'{D}/draw/{SET}_{DET}', exist_ok=True)
path = f'{D}/draw/{SET}_{DET}/video_{tag}' + (f'_{A_}-{B_}' if A_ is not None else '') + '.mp4'; base = path[:-4]; k = 2
while os.path.exists(path): path = f'{base}_v{k}.mp4'; k += 1   # never overwrite
tmp = f'{path[:-4]}_tmpframes'; os.makedirs(tmp, exist_ok=True)   # frames streamed to disk (a list of 1500 panels would need ~2 GB RAM)
FRS = list(range(len(T))) if A_ is None else list(range(A_, B_ + 1))
for i_, f in enumerate(FRS):
    cl = cv2.imread(f'{D}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED); img = cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg')
    cv2.imwrite(f'{tmp}/{i_:05d}.png', panel(img, [unpack(p) for p in FR.get(f, [])], half(cl >= 10), half((cl >= 1) & (cl <= 3)), [],
                [f'{tag} t {T[f]:5.1f}s', f'{DET}' + ('' if f in FR else ' (no output)'), f'animal px {int((cl >= 10).sum())}']))
import subprocess, shutil
subprocess.run(['ffmpeg', '-n', '-loglevel', 'error', '-framerate', str(50 / 3), '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', '-crf', '22', path], check=True)
shutil.rmtree(tmp)
pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,codec_tag_string,pix_fmt,nb_frames', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()
dec = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'null', '-'], capture_output=True, text=True)
print(path, pr, 'decode ok' if dec.returncode == 0 and not dec.stderr.strip() else 'DECODE ERR ' + dec.stderr[:200])

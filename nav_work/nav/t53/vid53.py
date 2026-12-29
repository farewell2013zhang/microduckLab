"""t53/vid53.py TAG a b OUT.mp4: original | fixed side by side (replaced region outlined magenta in a third panel), 15 fps H.264"""
import sys, os, subprocess, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; tag, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
tmp = out + '_tmp'; os.makedirs(tmp, exist_ok=True)
for k, i in enumerate(range(a, b + 1)):
    o = cv2.imread(f'{N}/t34/runs/{tag}_frames/{i:06d}.jpg'); f = cv2.imread(f'{N}/t53/runs/{tag}_frames/{i:06d}.jpg'); g = f.copy()
    p = f'{N}/t53/rend/{tag}/m{i:06d}.npy'
    if os.path.exists(p):
        M = np.unpackbits(np.load(p))[:640 * 360].reshape(640, 360).astype(np.uint8)
        cs, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(g, cs, -1, (255, 0, 255), 2)
    for im, t in ((o, f'{tag[-4:]} f{i} original'), (f, 'fixed'), (g, 'replaced')):
        cv2.putText(im, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3); cv2.putText(im, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(f'{tmp}/{k:05d}.png', np.hstack([o, f, g]))
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '15', '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', '-crf', '20', out], check=True)
for x in os.listdir(tmp): os.remove(f'{tmp}/{x}')
os.rmdir(tmp)
pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,codec_tag_string,nb_frames', '-of', 'csv=p=0', out], capture_output=True, text=True).stdout.strip()
dec = subprocess.run(['ffmpeg', '-v', 'error', '-i', out, '-f', 'null', '-'], capture_output=True, text=True).stderr.strip()
print(out, pr, 'decode', 'ok' if not dec else dec)

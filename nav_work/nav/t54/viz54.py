"""t54/viz54.py: depth-memory visualisation of the failure windows: original | STORED inverse depth (memory, grey = unknown) | TRUE inverse
depth | tolerance with memory (T53n where unknown) | T53n tolerance. Inverse depth log colour 0.15..8 /m (turbo, red = near); tolerance
0..30 half px (inferno). White outline = truth mover. -> draw/depth_<win>/fNNNNNN.jpg + draw/depth_<win>.mp4 (H.264 avc1, 3 fps)."""
import os, glob, subprocess, numpy as np, cv2
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t54'; N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
WIN = [('s217_3944', 't42v_l_s217', 3938, 3960), ('s233_2357', 't42v_l_s233', 2350, 2372), ('s270_5746', 't54a_l_s270', 5740, 5760)]


def cinv(x):
    ok = np.isfinite(x); v = np.clip((np.log(np.maximum(np.nan_to_num(x), 0.15)) - np.log(0.15)) / (np.log(8) - np.log(0.15)), 0, 1)
    im = cv2.applyColorMap((255 * v).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (70, 70, 70); return im


def ctol(x):
    ok = np.isfinite(x); v = np.clip(np.nan_to_num(x) / 30.0, 0, 1)
    im = cv2.applyColorMap((255 * v).astype(np.uint8), cv2.COLORMAP_INFERNO); im[~ok] = (70, 70, 70); return im


def main():
    for nm, tag, a, b in WIN:
        S = np.load(sorted(glob.glob(f'{D}/out/{tag}_*.samp.npz'))[0]); T = np.load(f'{D}/depth/{tag}.npz')
        mv = np.unpackbits(T['mover'], axis=-1)[..., :180].astype(bool); ti = {int(f): i for i, f in enumerate(T['frames'])}
        si = {int(f): i for i, f in enumerate(S['frames'])}; od = f'{D}/draw/depth_{nm}'; os.makedirs(od, exist_ok=True); k = 0
        for f in range(a, b + 1):
            if f not in si or f not in ti: continue
            i, j = si[f], ti[f]
            im = cv2.resize(cv2.imread(f'{N}/t53/runs/{tag}_frames/{f:06d}.jpg'), (180, 320), interpolation=cv2.INTER_AREA)
            tolM = S['tolM'][i].astype(np.float32); tolN = S['tolN'][i].astype(np.float32)
            P = [im, cinv(S['rc'][i].astype(np.float32)), cinv(T['inv'][j].astype(np.float32)), ctol(tolM), ctol(tolN)]
            cs, _ = cv2.findContours(mv[j].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            out = []
            for p, lab in zip(P, ['original', 'stored inv depth', 'true inv depth', 'tol (memory)', 'tol T53n']):
                p = cv2.resize(p, (360, 640), interpolation=cv2.INTER_NEAREST)
                cv2.drawContours(p, [2 * c for c in cs], -1, (255, 255, 255), 1)
                cv2.putText(p, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3); cv2.putText(p, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                out.append(p)
            img = np.hstack(out); kn = np.isfinite(S['lo'][i].astype(np.float32)) & S['tex'][i]
            txt = f'{tag} f{f}  known {kn.sum()}/{S["tex"][i].sum()} tex px  med tol mem {np.nanmedian(tolM[S["tex"][i]]):.1f} / T53n {np.nanmedian(tolN[S["tex"][i]]):.1f} half px'
            cv2.putText(img, txt, (6, 630), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3); cv2.putText(img, txt, (6, 630), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imwrite(f'{od}/f{f:06d}.jpg', img); cv2.imwrite(f'{od}/seq{k:04d}.jpg', img); k += 1
        mp4 = f'{D}/draw/depth_{nm}.mp4'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', '3', '-i', f'{od}/seq%04d.jpg', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-tag:v', 'avc1', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', mp4], check=True)
        for s in glob.glob(f'{od}/seq*.jpg'): os.remove(s)
        print(nm, k, 'frames ->', mp4, flush=True)


if __name__ == '__main__':
    main()

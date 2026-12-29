"""t58/miss57.py NAME CAND REFDIR TAG [TAG ...]: moving truth segments (post51 per-frame rules as prb57, runs of moving frames gap <= 3, >= 3 frames)
that REF found (>= 1 hit; T53n chunks in REFDIR) but CAND (t58/out/sets/NAME/CAND) misses entirely -> every frame of such a segment drawn
original | result (CAND) into draw/sets/NAME_CAND/missed/, list res/sets/missed_NAME_CAND.txt"""
import sys, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t58')
import prb58 as P, lk51 as LK, numpy as np
name, cand, refdir, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
od = f'{P.D}/draw/sets/{name}_{cand}/missed'; os.makedirs(od, exist_ok=True); L = []; nseg = 0
for tag in tags:
    FA = P.load(refdir, tag); FB = P.load(f'{P.D}/out/sets/{name}/{cand}', tag); fr = sorted(FB)
    A = P.per_frame(tag, FA, fr); B = P.per_frame(tag, FB, fr); clip, S = P.CL_[tag]
    for sg in P.segs(A):
        if any(A[f]['hit'] for f in sg) and not any(B.get(f, {}).get('hit') for f in sg):
            nseg += 1; L.append(f'# {tag} segment {sg[0]}-{sg[-1]} ({len(sg)} moving frames): ref hits {sum(A[f]["hit"] for f in sg)}, {cand} 0')
            for f in sg:
                tmh = P.TR[(tag, f)]; bl = LK.leak_blobs(FB[f], tmh)
                pan = LK.draw_panel(clip.img(f), FB[f], tmh, [f'{cand} {tag[-4:]} f{f}', f'NEWLY MISSED vs {os.path.basename(refdir)}', f'speed {clip.Z["tspeed"][f]:.2f}'], bl)
                p = f'{od}/missed_{tag[-4:]}_{f}.jpg'; P.cv2.imwrite(p, pan, [P.cv2.IMWRITE_JPEG_QUALITY, 80]); L.append(p)
os.makedirs(f'{P.D}/res/sets', exist_ok=True)
open(f'{P.D}/res/sets/missed_{name}_{cand}.txt', 'w').write(f'# {name} {cand}: {nseg} segments newly missed vs {os.path.basename(refdir)}\n' + '\n'.join(L) + '\n'); print(name, cand, 'newly missed segments', nseg)

"""t36/facts36.py TAG:F1,F2,..: per frame: truth dist / speed / truth px / bbox, lock state + point, net mask px total and on target."""
import sys, json, glob, numpy as np, cv2
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7','g7','t19/truth'): sys.path.insert(0,f'{N}/{p}')
from load import load
from truth19 import truth_v19
for arg in sys.argv[1:]:
    tag, fs = arg.split(':'); fs = [int(x) for x in fs.split(',')]
    G=load(tag,f'{N}/t9/runs')['F']; rows=[json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')]
    sc=np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v19.npz'); Z={k:v for k,v in np.load(f'{N}/t19/truth/{tag}.truth19.npz').items()}
    D={}
    for fp in sorted(glob.glob(f'{N}/t19/cache_real/{tag}.c*.npz')):
        z=np.load(fp)
        for k in z.files:
            if k.startswith('i_'): D[int(z[k])]=(fp,k[2:])
    for i in fs:
        bgr=cv2.imread(G['path'][i]); h,w=bgr.shape[:2]; tm=truth_v19(bgr,Z,i)[0].astype(bool); ys,xs=np.nonzero(tm)
        ni=i if i in D else (i-1 if i-1 in D else None); nm=None
        if ni is not None:
            fp,k=D[ni]; nm=np.unpackbits(np.load(fp)['mask_'+k])[:h*w].reshape(h,w).astype(bool)
        r=rows[i]; bb=f"x{xs.min()}-{xs.max()} y{ys.min()}-{ys.max()}" if len(xs) else '-'
        print(f"{tag} f{i} dist {Z['dist'][i]:.2f} speed {Z['speed'][i]:.2f} vis {int(sc['vis'][i])} on {int(sc['on'][i])} trk {int(sc['trk'][i])} "
              f"truthpx {tm.sum()} {bb} | lock {r['st']} uv {r.get('u')},{r.get('v')} | net px {None if nm is None else int(nm.sum())} on-target {None if nm is None else int((nm&tm).sum())} img {w}x{h}")

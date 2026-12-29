"""t58/devscore58.py CDIR TAG A B: per frame hit / false / spill blobs (with minor58 features) of chunk outputs in CDIR, frames A..B (fixed truth unless TRUTH=old)."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t58')
import prb58 as P, lk51 as LK, minor58 as MN
cdir, tag, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
FR = P.load(cdir, tag); fr = [f for f in sorted(FR) if a <= f <= b]; R = P.per_frame(tag, FR, fr); clip, S = P.CL_[tag]
for f in fr:
    if f not in R: print(f, 'not scored'); continue
    r = R[f]; tmh = P.TR[(tag, f)]; bl = LK.leak_blobs(FR[f], tmh); k, fs = MN.frame_kind(clip.img(f), bl, tmh)
    print(f, f"mov {int(r['mov'])} hit {int(r['hit'])} false {int(r['false'])} iou {r['iou']:.2f} det {r['det']} spill {k} {fs}")

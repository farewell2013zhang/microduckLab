"""How well is the floor known? The network's floor probability (recorded as floor_prob) against the truth
(the floor geom in the segmentation render; shadows and reflections on it are floor too, being where the
floor is). Truth is used here only to measure.

  python debug/design_038/floor_check.py data/seq037F6 [data/held037F6 ...]
"""

import glob
import sys
from pathlib import Path

import cv2
import numpy as np


def main():
    for folder in sys.argv[1:]:
        print(folder)
        tot = np.zeros(4)
        for path in sorted(glob.glob(f"{folder}/*.npz")):
            z = np.load(path)
            seg = z["seg_id"]
            fp = z["floor_prob"]
            if fp.ndim != 3:
                print("  ", Path(path).stem, "no floor_prob recorded")
                continue
            # the floor geom: the commonest id along the bottom rows over the run
            ids, cnt = np.unique(seg[:, -40:], return_counts=True)
            floor_id = int(ids[np.argmax(cnt)])
            c = np.zeros(4)  # tp, fp, fn, fn near objects
            near_n = 0
            for f in range(1, len(seg), 3):
                truth = seg[f] == floor_id
                said = fp[f].astype(np.float32) > 0.5
                thing = ~truth & (seg[f] >= 0)
                near = cv2.dilate(thing.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~thing  # floor within 4 px of an object
                c += [(truth & said).sum(), (~truth & said).sum(), (truth & ~said).sum(), (near & truth & ~said).sum()]
                near_n += int((near & truth).sum())
            prec = c[0] / max(c[0] + c[1], 1)
            rec = c[0] / max(c[0] + c[2], 1)
            print(f"  {Path(path).stem:28s} precision {100 * prec:5.1f}  recall {100 * rec:5.1f}  floor near objects missed {100 * c[3] / max(near_n, 1):5.1f} %")
            tot += c
        print(f"  {'ALL':28s} precision {100 * tot[0] / max(tot[0] + tot[1], 1):5.1f}  recall {100 * tot[0] / max(tot[0] + tot[2], 1):5.1f}")


if __name__ == "__main__":
    main()

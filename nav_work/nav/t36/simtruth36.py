"""t36/simtruth36.py: cache sim truth speed / still_s / unk / fps per sequence (5 held-out domains + long) -> t36/res/simtruth36.npz."""
import sys, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, f'{N}/t34')
import sim31, sim34, fin31  # noqa
out = {}
for dom in fin31.DOMS + ['long']:
    for q in sim31.seqs(dom):
        Z = sim31.truth(q); k = q.replace('/', '__')
        out[f'{k}|speed'] = np.asarray(Z['speed'], float); out[f'{k}|still'] = np.asarray(Z['still_s'], float)
        out[f'{k}|unk'] = np.asarray(Z['unk'], bool); out[f'{k}|fps'] = np.array(float(Z['fps']))
    print(dom, flush=True)
np.savez_compressed(f'{N}/t36/res/simtruth36.npz', **out)

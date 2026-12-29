"""t41/sim41.py VAR DOMAIN [DOMAIN...]: run the T41 labeller (setting S) + eval on vision-sim held-out sequences; prints tables per domain.
Out: t41/out/VAR_sim/<seq>_S.{p1,lab}.npz, t41/res/evs_VAR_<seq>.npz."""
import sys, os, time, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t41', 't31', 't34'): sys.path.insert(0, f'{N}/{p}')
import lab41 as L, eval41 as E, sim31, sim34  # noqa

var = sys.argv[1]; doms = sys.argv[2:]; od = f'{N}/t41/out/{var}_sim'; os.makedirs(od, exist_ok=True)
dd = f'{N}/t41/draw/{var}_sim'; os.makedirs(dd, exist_ok=True)
allT = []; secs = []; nfr = 0
for dom in doms:
    Ts = []
    for seq in (sim34.seqs(dom) if dom == 'long' else sim31.seqs(dom)):
        k = seq.replace('/', '__'); ef = f'{N}/t41/res/evs_{var}_{k}.npz'
        if os.path.exists(ef) and not os.environ.get('REDO'):
            Ts.append(dict(np.load(ef))); continue
        t0 = time.time(); src = L.SimSrc(seq, 'S'); stem = f'{od}/{src.tag}'
        if not os.path.exists(f'{stem}.p1.npz'): L.pass1(src, f'{stem}.p1.npz')
        L.pass2(src, f'{stem}.p1.npz', f'{stem}.lab.npz'); secs.append(time.time() - t0); nfr += src.n
        E._SRC.clear(); E._SRC[seq] = src
        Ts.append(E.eval_sim(seq, f'{stem}.lab.npz', ef, dd, 2))
        os.remove(f'{stem}.p1.npz') if os.environ.get('KEEP1') is None else None
        print(seq, src.n, 'frames', round(secs[-1], 1), 's', flush=True)
    print('\n'.join(E.table(dom, Ts)), flush=True); allT += Ts
print('\n'.join(E.table('ALL ' + '+'.join(doms), allT)))
if nfr: print(f'speed {sum(secs) / nfr:.3f} s/frame (all frames incl. not handled, p1+p2, load)')

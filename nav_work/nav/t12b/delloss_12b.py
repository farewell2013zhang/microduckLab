"""t12b/delloss_12b.py RUNDIR FZDIR ARM SEEDS: on-target tracked visible net rows with the APP gate active: loss of the lock
within the next 8 frames after (a) all reachable blobs deleted, (b) some deleted, (c) none deleted."""
import sys, json, numpy as np
RD, FZ, arm = sys.argv[1:4]; SEEDS = sys.argv[4].split(',')
C = {k: [0, 0] for k in ('all', 'some', 'none', 'noblob')}
for s in SEEDS:
    tag = f'{arm}_l_s{s}'; Z = np.load(f'{FZ}/frames_{tag}_live_v.npz'); trk, vis, on = Z['trk'], Z['vis'], Z['on']; n = len(trk)
    K = [json.loads(l) for l in open(f'{RD}/{tag}.trk_live.jsonl')][:n]
    for i in range(n - 8):
        a = K[i].get('app')
        if a is None or K[i].get('skip') or not (trk[i] and vis[i] and on[i]): continue
        k = ('noblob' if a[0] == 0 else 'none') if a[1] == 0 else ('all' if a[1] == a[0] else 'some')
        C[k][0] += 1; C[k][1] += int((~trk[i + 1:i + 9]).any())
for k, (m, l) in C.items(): print(f'{arm} on-target net rows with {k} deleted: {m}, lock lost within 8 frames {l} = {100*l/max(m,1):.1f}%')

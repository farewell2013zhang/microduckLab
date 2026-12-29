"""t17/a17.py DIR SUF: per-source wrong-lock attribution + simulated output-confidence gate (NC strong frames, sticky)
from replay rows DIR/out/REC.trk_rp_SUF.jsonl and truth DIR/frames_REC_rp_SUF_v.npz. kept proxy = trk&on&vis / vis."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
D, suf = sys.argv[1], sys.argv[2]
src = {}; G = {nc: dict(aw=0, trk=0, kp=[], vw=0, tv=0) for nc in range(0, 6)}; kj = []
for r in RECS:
    L = [json.loads(l) for l in open(f'{N}/{D}/out/{r}.trk_rp_{suf}.jsonl')]
    Z = np.load(f'{N}/{D}/frames_{r}_rp_{suf}_v.npz'); trk, vis, on = Z['trk'], Z['vis'], Z['on']
    kj.append(json.load(open(f'{N}/{D}/out/{r}.score_rp_{suf}_v_h.json'))['h']['kept_vis_pct'])
    n = min(len(L), len(trk)); kind = 'net'; ns = np.zeros(n, int); hold = np.zeros(n, bool); kinds = []
    prev_t = False; prev_p = ''; lastns = 0
    for i in range(n):
        x = L[i]; t = x['st'] == 'track'; tr = x['tr'] or []
        h = 'hold' in tr; hold[i] = h and t
        if t and not h and (not prev_t or x['path'] != prev_p):
            kind = tr[3] if len(tr) > 3 and tr[3] in ('chain', 'mem') else 'net'
        if t and not h: lastns = tr[1] if len(tr) > 1 and isinstance(tr[1], int) else 0
        ns[i] = lastns if t else 0
        kinds.append(('hold' if h else kind) if t else '-')
        prev_t = t and not h; prev_p = x['path'] if prev_t else ''
    kinds = np.array(kinds)
    for k in ('net', 'chain', 'mem', 'hold'):
        s = src.setdefault(k, [0, 0, 0]); m = trk[:n] & (kinds == k)
        s[0] += int(m.sum()); s[1] += int((m & ~on[:n]).sum()); s[2] += int((m & ~vis[:n]).sum())
    for nc in G:
        c = trk[:n] & (ns >= nc)
        g = G[nc]; g['aw'] += int((c & ~on[:n]).sum()); g['trk'] += int(c.sum()); g['vw'] += int((c & vis[:n] & ~on[:n]).sum()); g['tv'] += int((c & vis[:n]).sum())
        g['kp'].append(100 * (c & vis[:n] & on[:n]).sum() / max(vis[:n].sum(), 1))
print('kept json mean', round(float(np.mean(kj)), 1))
for k, s in src.items(): print(f'src {k:6s} trk {s[0]:6d} wrong {s[1]:6d} ({100*s[1]/max(s[0],1):.0f}%) inv-wrong {s[2]:6d}')
for nc, g in G.items(): print(f'NC>={nc} AW/trk {100*g["aw"]/max(g["trk"],1):5.1f} vw {100*g["vw"]/max(g["tv"],1):5.1f} keptproxy {np.mean(g["kp"]):5.1f} trk {g["trk"]}')

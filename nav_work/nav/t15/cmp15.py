"""t15/cmp15.py: T15 replay table, t9b 37/39/42, h2 = F1 + A2 + c3: base vs STEPFIX for Be7f / Et13e3. Columns: on / wrong share of
visible frames, vis-wrong (score h), kept (pooled weighted by visible frames), new wrong locks, fresh / slide vis-wrong frames
(t13a/why_13 one()), net false blobs per net frame + mover recall (blobs15), registration residual (phase correlation of the
floor-carried previous frame at 90x160, px; frames with |shift| known) and mean abs diff before / after the refinement.
Variants (args, default all): base, sf (STEPFIX), rs (REALSTEP=real), rsf (REALSTEP=real + STEPFIX)."""
import sys, json, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t15'; R9 = f'{N}/t9/runs'
sys.path.insert(0, f'{N}/t13a'); import why_13 as W
W.O = O
tags = ['t9b_l_s37', 't9b_l_s39', 't9b_l_s42']
print(f"{'variant':12s} {'rec':10s} {'on%':>5s} {'wrong%':>6s} {'viswr%':>6s} {'kept':>5s} {'to_wr':>5s} {'fresh':>5s} {'slide':>5s} | {'fb/f':>5s} {'rec':>5s} | {'res0':>5s} {'res1':>5s} {'mad0':>5s} {'mad1':>5s} {'sf ms':>5s}")
for net in ('Be7f', 'Et13e3'):
    for v in sys.argv[1:] or ('base', 'sf', 'rs', 'rsf', 'rsT', 'rsm', 'rsx', 'sfm'):
        mode = f'rp_{v}_{net}'; P = dict(vis=0, on=0, wr=0, vw=0, tv=0, tw=0, kn=0, fr=0, sl=0, fb=0, nf=0, rc=0, nr=0); RS = []
        for t in tags + ['pooled']:
            if t != 'pooled':
                fz = f'{O}/frames_{t}_{mode}_v.npz'
                if not os.path.exists(fz): continue
                Fz = np.load(fz); vis, trk, on = Fz['vis'], Fz['trk'], Fz['on']
                h = json.load(open(f'{O}/out/{t}.score_{mode}_v_h.json'))['h']
                r = W.one(t, R9, None, fz, f'{O}/out/{t}.trk_{mode}.jsonl')
                fr = sum(s['nvw'] for s in r['segs'] if s['ty'] == 'fresh'); sl = sum(s['nvw'] for s in r['segs'] if s['ty'] == 'slide')
                cd = f'cache_{net}' if v == 'base' else 'cache_rs_' + net if v == 'rsT' else f'cache_{v}_{net}'
                bj = f'{O}/res/blobs_{cd}_{t}.json'; b = json.load(open(bj)) if os.path.exists(bj) else None
                rows = [json.loads(l) for l in open(f'{O}/out/{t}.trk_{mode}.jsonl')]
                A = np.array([x['sf'] for x in rows if x.get('sf')]); ms = np.median([x['T'].get('sf', np.nan) for x in rows if x.get('T')])
                RS.append(A)
                d = dict(vis=int(vis.sum()), on=int((vis & trk & on).sum()), wr=int((vis & trk & ~on).sum()), vw=h['vis_wrong_s'], tv=h['track_vis_s'],
                         tw=h['to_wrong'], kn=h['kept_vis_pct'] * int(vis.sum()), fr=fr, sl=sl, fb=b['false_blobs_per_frame'] * b['frames'] if b else 0,
                         nf=b['frames'] if b else 0, rc=(b['mov_recall'] or 0) * b['mov_frames'] if b else 0, nr=b['mov_frames'] if b else 0)
                for k in P: P[k] += d[k]
            else:
                d = P; A = np.concatenate(RS) if RS else np.zeros((0, 8)); ms = np.nan
            if not len(A): continue
            print(f"{net + ' ' + v:12s} {t:10s} {100*d['on']/d['vis']:5.1f} {100*d['wr']/d['vis']:6.1f} {100*d['vw']/max(d['tv'],1e-9):6.1f} {d['kn']/d['vis']:5.1f} {d['tw']:5d} {d['fr']:5d} {d['sl']:5d} | "
                  f"{d['fb']/max(d['nf'],1):5.2f} {d['rc']/max(d['nr'],1):5.3f} | {np.median(np.hypot(A[:,0],A[:,1])):5.2f} {np.median(np.hypot(A[:,3],A[:,4])):5.2f} {np.median(A[:,2]):5.2f} {np.median(A[:,5]):5.2f} {ms:5.2f}")

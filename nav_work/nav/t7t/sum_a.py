"""t7t/sum_a.py TAG [TAG...]: design 055 T7t task A summary of t7/runs/TAG.diag_a.jsonl (t7t/diag_a.py) with TAG.truth.npz.
Moving = box speed > 0.1 m/s, visible = >= 40 box px (t7/score.py). 'On' = tracking with object-mask pixels on the box
(dilated 6 px) or the point within 25 px of a box pixel is approximated by om_on > 0."""
import sys, json, numpy as np
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs'


def pct(a): return round(100 * float(np.mean(a)), 1) if len(a) else None
def q(a, p=(50, 90)): return [round(float(np.percentile(a, x)), 1) for x in p] if len(a) else None


res = {}
for tag in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f'{RUNS}/{tag}.diag_a.jsonl')]
    Z = np.load(f'{RUNS}/{tag}.truth.npz'); n = len(rows)
    spd = Z['speed'][:n]; vis = np.array([r['box_px'] >= 40 for r in rows]) & (Z['inview'][:n] > 0)
    mv = spd > 0.1
    N = [r for r, a, b in zip(rows, vis, mv) if a and b and r['net'] and 'flag_box' in r]
    big = [r for r in N if r['box_px'] >= 400]
    o = {}
    o['net_frames_vis_moving'] = len(N)
    fb = np.array([r['flag_box'] for r in N]); bp = np.array([r['box_px'] for r in N]); fr = np.array([r['flag_ring'] for r in N]); fe = np.array([r['flag_else'] for r in N])
    o['box_px_p50_p90'] = q(bp)
    o['flag_box_px_p50_p90'] = q(fb); o['flag_box_gt0_pct'] = pct(fb > 0); o['flag_box_gt2pct_pct'] = pct(fb > 0.02 * bp)
    o['flag_box_gt2pct_pct_big'] = pct(np.array([r['flag_box'] > 0.02 * r['box_px'] for r in big]))
    o['recall_p50_p90'] = [round(float(np.percentile(fb / bp, x)), 3) for x in (50, 90)]
    o['flag_ring_px_p50_p90'] = q(fr); o['flag_else_px_p50_p90'] = q(fe)
    o['ring_share_of_flags_near_box'] = round(float(fr.sum() / max(1, fr.sum() + fb.sum())), 2)
    hasc = np.array([len(r['cands_on']) > 0 for r in N]); okc = np.array([any(c['ok'] for c in r['cands_on']) for r in N])
    o['box_cand_pct'] = pct(hasc); o['box_cand_acquirable_pct'] = pct(okc)
    hits = [max(c['hits'] for c in r['cands_on']) for r in N if r['cands_on']]
    trav = [max(c['travel'] for c in r['cands_on']) for r in N if r['cands_on']]
    area = [max(c['area'] for c in r['cands_on']) for r in N if r['cands_on']]
    o['box_cand_maxhits_p50_p90'] = q(hits); o['box_cand_travel_p50_p90'] = q(trav); o['box_cand_area_p50_p90'] = q(area)
    o['box_cand_light_gt05_pct'] = pct(np.array([all(c['light'] > 0.5 for c in r['cands_on']) for r in N if r['cands_on']]))
    o['off_acquirable_pct'] = pct(np.array([r['off_ok'] > 0 for r in N]))
    o['off_faster_than_box_pct'] = pct(np.array([r['fast_off'] > r['fast_on'] for r in N if r['cands_on']]))
    # contrast on all visible frames with box >= 400 px
    C = [r for r, a in zip(rows, vis) if a and r['box_px'] >= 400 and r.get('dE') is not None]
    o['dE_p10_p50_p90'] = q([r['dE'] for r in C], (10, 50, 90)); o['dL_p50'] = q([r['dL'] for r in C], (50,))
    o['grad_in_edge_ring_p50'] = [q([r[k] for r in C if r.get(k) is not None], (50,))[0] for k in ('grad_in', 'grad_edge', 'grad_ring')]
    # tracking on the box
    st = np.array([r['st'] == 'track' for r in rows])
    on = np.array([r['st'] == 'track' and r.get('om_on', 0) > 0 for r in rows])
    T = [r for r, a in zip(rows, on) if a]
    o['om_on_share_p50_when_on'] = round(float(np.median([r['om_on'] / max(1, r['om_px']) for r in T])), 2) if T else None
    o['tg_on_share_p50_when_on'] = round(float(np.median([r['tg_on'] / max(1, r['tg_n']) for r in T if r.get('tg_n')])), 2) if T else None
    # wrong-lock onsets: a 'track' run off the box
    kinds = {'acquire_off_box': 0, 'switch_off_box': 0, 'slide': 0}; slide_info = []
    for i in range(1, n):
        if st[i] and not on[i] and not (st[i - 1] and not on[i - 1]):
            r, p = rows[i], rows[i - 1]
            if not st[i - 1]: kinds['acquire_off_box'] += 1
            elif r['path'] != p['path']: kinds['switch_off_box'] += 1
            else:
                kinds['slide'] += 1
                # the last on frame before: share of object mask / target points on the box
                j = i - 1
                slide_info.append(dict(i=i, vis=bool(vis[i]), om_on=p.get('om_on', 0) / max(1, p.get('om_px', 1)), tg_on=(p.get('tg_on', 0) / max(1, p.get('tg_n', 1))) if p.get('tg_n') else None,
                                       om_grow=(r.get('om_px', 0) / max(1, p.get('om_px', 1)))))
    o['wrong_onsets'] = kinds
    if slide_info:
        o['slide_vis_pct'] = pct(np.array([s['vis'] for s in slide_info]))
        o['slide_prev_om_on_p50'] = round(float(np.median([s['om_on'] for s in slide_info])), 2)
        tg = [s['tg_on'] for s in slide_info if s['tg_on'] is not None]
        o['slide_prev_tg_on_p50'] = round(float(np.median(tg)), 2) if tg else None
    lp = [r['path'][:4] for r, a, b in zip(rows[1:], st[1:], st[:-1]) if a and not b]
    o['lock_starts'] = len(lp)
    res[tag] = o
    print(tag, json.dumps(o, indent=0))
json.dump(res, open(f'{RUNS}/sum_a_{"_".join(sys.argv[1:])}.json', 'w'), indent=1)

"""t7u/table_u.py: h2 vs U1 / U2 per recording (score_h metrics) + U events, drift onto background and occlusion behaviour
(from t7u/out frames npz + jsonl): hid_track_s = tracking while the mover is not visible; hid_inimg_bad_s = of that, the
point is in the image but the bearing is > 10 deg off (holding background)."""
import json, numpy as np
R = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs'; O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7u/out'
T = ['t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9']
print('tag var | kept_vis% vis_wrong% pred_ok% to_wrong bad% | track_s vis_wrong_s wrong_ev | hid_track_s hid_inimg_bad_s | events')
for t in T:
    for v in ('h2', 'U1', 'U2'):
        if v == 'h2':
            m = 'aligned_Be7f_h2b' if t == 't7t_l_s8' else 'aligned_Be7f_h2'; S = json.load(open(f'{R}/{t}.score_{m}_h.json')); fz = None; ev = ''
            try: fz = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7h/frames_{t}_{m}.npz')
            except Exception: pass
        else:
            S = json.load(open(f'{O}/{t}.score_aligned_{v}_h.json')); fz = np.load(f'{O}/frames_{t}_aligned_{v}.npz')
            rows = [json.loads(l) for l in open(f'{O}/{t}.trk_aligned_{v}.jsonl')]; c = {}
            for r in rows:
                for e in r['ev'].split('+'):
                    if e: c[e] = c.get(e, 0) + 1
            ev = c
        h = S['h']; fps = S['fps']
        hb = ''
        if fz is not None:
            hid = fz['trk'] & ~fz['vis']; bad = hid & ~fz['offi'] & ~(fz['herr'] <= 10)
            hb = f"{hid.sum() / fps:6.1f} {bad.sum() / fps:6.1f}"
        print(f"{t} {v} | {h['kept_vis_pct']:5.1f} {100 * h['vis_wrong_share']:5.1f} {100 * h['pred_correct_share']:5.1f} {h['to_wrong']:3d} {100 * h['bad_share']:5.1f} | "
              f"{h['track_s']:6.1f} {h['vis_wrong_s']:6.1f} {S['wrong']['events']:4d} | {hb} | {ev}")

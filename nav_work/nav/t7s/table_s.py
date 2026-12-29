"""t7s/table_s.py SUF...: score_h key numbers per recording (kept-visible %, visible-wrong %, to_wrong, bad share %)."""
import sys, json, os
for t in ('t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9'):
    row = [t]
    for s in sys.argv[1:]:
        f = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7s/out/{t}.score_aligned_H_{s}_h.json'
        if not os.path.exists(f): row.append(f'{s}: -'); continue
        h = json.load(open(f))['h']
        row.append('%s: %.1f/%.1f/%d/%.1f' % (s, h['kept_vis_pct'], 100 * h['vis_wrong_share'], h['to_wrong'], 100 * h['bad_share']))
    print('  '.join(row))

"""t7r/table_r.py SUF...: score_h metrics per tag for h2 / EQ (T7h / T7q references, Python epi) and the t7r streams
(FU / H / E for each SUF when present): kept-visible %, visible-wrong %, predicting-correct %, to_wrong, bad share %,
first-correct-lock median s (acquire median)."""
import sys, json, os
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs'; Q = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q/out'; O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/out'
REF = {'t7r_l_s8': ('h2', 'EQ_q2b'), 't7r_l_s9': ('h2', 'EQ_q2c'), 't7t_l_s8': ('h2b', 'EQ_q2b'), 't7t_l_s9': ('h2', 'EQ_q2b')}
def row(p):
    if not os.path.exists(p): return None
    r = json.load(open(p)); h = r['h']; a = r['acquire']
    return '%5.1f %5.1f %5.1f %3d %5.1f %5s' % (h['kept_vis_pct'], 100 * h['vis_wrong_share'], 100 * h['pred_correct_share'], h['to_wrong'], 100 * h['bad_share'],
                                           '%.2f' % a['median_s'] if a['median_s'] is not None else '-')
print('%-10s %-10s %5s %5s %5s %3s %5s %5s' % ('tag', 'tracker', 'keptV', 'visW', 'predC', 'toW', 'bad', 'acq'))
for tag, (h, e) in REF.items():
    for nm, p in (('h2', f'{RUNS}/{tag}.score_aligned_Be7f_{h}_h.json'), ('EQ', f'{Q}/{tag}.score_aligned_{e}_h.json')):
        print('%-10s %-10s %s' % (tag, nm, row(p)))
    for s in sys.argv[1:]:
        for k in ('H', 'E', 'FU'):
            r = row(f'{O}/{tag}.score_aligned_{k}{s}_h.json')
            if r: print('%-10s %-10s %s' % (tag, k + s, r))

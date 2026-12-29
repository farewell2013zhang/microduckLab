"""t7i/summ_i.py TAG:SUF ...: the section 29 columns + block I from logs/sc_TAGSUF.log"""
import json, sys
for a in sys.argv[1:]:
    t, s = a.split(':'); L = open(f'logs/sc_{t}{s}.log').read().splitlines()
    h = json.loads([l for l in L if l.startswith('H ')][0][2:]); I = json.loads([l for l in L if l.startswith('I ')][0][2:])
    print(f'{t}{s}: keptvis %.1f viswrong %.1f predok %.1f to_wrong %d bad %.1f | track %.0fs hid %.0fs' % (h['kept_vis_pct'], 100 * h['vis_wrong_share'], 100 * h['pred_correct_share'], h['to_wrong'], 100 * h['bad_share'], h['track_s'], h['track_hid_s']))
    for g in ('all', 'after_on'):
        print('   ', g, ' '.join(f'{k[len(g) + 1:]}={v}' for k, v in I.items() if k.startswith(g + '_')))

"""fst.py FILE.jsonl...: score reloc.py lines. known: right (< 0.2 m and < 5 deg), wrong (> 0.3 m or > 10 deg), else rough;
unknown: missed when a stored spin lies within 1 m of the truth (nearest_stored_m), else correct silence."""
import sys, json
for fn in sys.argv[1:]:
    L = [json.loads(l) for l in open(fn) if l.strip()]
    r = dict(right=[], rough=[], wrong=[], missed=[], silent=[], other=[])
    for d in L:
        tag = d.get('qspin', d['q'])
        if d['result'] == 'known':
            e, a = d['err_m'], abs(d['err_deg'])
            k = 'right' if e < 0.2 and a < 5 else 'wrong' if e > 0.3 or a > 10 else 'rough'
            r[k].append((tag, e, d['err_deg'], d['cam'], d['f']))
        elif d['result'] == 'unknown':
            ns = d.get('nearest_stored_m', 0)
            (r['missed'] if ns < 1.0 else r['silent']).append((tag, ns))
        else:
            r['other'].append((tag, d['result']))
    print(f"{fn}: {len(L)} queries: right {len(r['right'])}, rough {len(r['rough'])}, WRONG {len(r['wrong'])} {r['wrong']}, missed {len(r['missed'])} {r['missed']}, silent (no stored spin < 1 m) {len(r['silent'])}, other {r['other']}")
    if r['right']:
        print(f"   right: err max {max(x[1] for x in r['right']):.3f} m, {max(abs(x[2]) for x in r['right']):.1f} deg; rough {r['rough']}")

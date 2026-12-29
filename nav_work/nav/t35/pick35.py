"""t35/pick35.py twin|final ARMS...: T35 rule (fixed before any arm result).
Adopt-candidate: twin kept3 diff CI lower > 0 AND twin AW/trk diff CI upper < +1; AND every sim domain (simrec simreal photo style t13c long;
E and S) kept3 CI lower > -2 and AW CI upper < +2. BEST = passing arm with the largest twin kept3 gain.
twin : prints the arms to run on sim: those passing the twin part; if none, the 2 with the largest twin kept3 mean (report only).
final: writes res/pick35.txt (per-arm verdict, 'BEST <arm>|NONE', 'DRAW <arm>')."""
import sys, json, os
R = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t35/res'
J = lambda a: json.load(open(f'{R}/j_{a}.json')) if os.path.exists(f'{R}/j_{a}.json') else None
twin_ok = lambda j: j['twin']['kept3']['lo'] > 0 and j['twin']['aw']['hi'] < 1
if __name__ == '__main__':
    mode, arms = sys.argv[1], sys.argv[2:]
    arms = [a for a in arms if J(a)]
    if mode == 'twin':
        ok = [a for a in arms if twin_ok(J(a))]
        if not ok: ok = sorted(arms, key=lambda a: -J(a)['twin']['kept3']['d'])[:2]
        print(' '.join(ok))
    else:
        L = []; best = None
        for a in arms:
            j = J(a); t = j['twin']; why = []
            if not twin_ok(j): why.append(f"twin kept3 lo {t['kept3']['lo']:+.2f} / AW hi {t['aw']['hi']:+.2f}")
            worst = None
            if not j.get('sim'): why.append('no sim')
            else:
                for st in ('E', 'S'):
                    for dom, c in j['sim'][st].items():
                        if dom == 'ALL': continue
                        k3lo, awhi = c['kept3'][1], c['aw'][2]
                        if k3lo <= -2 or awhi >= 2: why.append(f'{dom} {st} kept3 lo {k3lo:+.2f} AW hi {awhi:+.2f}')
                        if worst is None or k3lo < worst[2]: worst = (dom, st, round(k3lo, 2), round(awhi, 2))
            ok = not why
            L.append(f"{a}: {'PASS' if ok else 'fail'} | twin kept3 {t['kept3']['d']:+.2f} [{t['kept3']['lo']:+.2f},{t['kept3']['hi']:+.2f}] {t['kept3']['better']}/12 AW {t['aw']['d']:+.2f} [{t['aw']['lo']:+.2f},{t['aw']['hi']:+.2f}]"
                     + (f" | sim worst kept3 {worst}" if worst else '') + (f" | {'; '.join(why)}" if why else ''))
            if ok and (best is None or t['kept3']['d'] > J(best)['twin']['kept3']['d']): best = a
        cand = [a for a in arms if J(a).get('sim')]
        draw = best or (max(cand, key=lambda a: J(a)['twin']['kept3']['d']) if cand else max(arms, key=lambda a: J(a)['twin']['kept3']['d']))
        L.append(f'BEST {best or "NONE"}'); L.append(f'DRAW {draw}')
        open(f'{R}/pick35.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

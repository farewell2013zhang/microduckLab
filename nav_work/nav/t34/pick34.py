"""t34/pick34.py twin|final ARMS...: T34 rule (fixed before any arm result).
twin : prints the sim arms to run: non-ToF arms (tvX -> vX, tpX -> pX) whose own or ToF twin passes the twin part
       (AW/trk CI upper < 0 AND kept3 CI lower > -0.5), deduplicated, at most 4 by twin AW mean; if none passes, the 2 non-ToF arms with the
       lowest twin AW mean (for the report; they cannot pass).
final: per arm: twin part + every sim domain (simrec simreal photo style t13c; E and S) kept3 CI lower > -2 and AW CI upper < +2 + long
       (E and S) kept3 CI lower > -2. ToF arms take the sim result of their non-ToF arm. BEST = passing arm with the largest twin AW cut.
       Writes res/pick34.txt (last line 'BEST <arm>|NONE' and 'DRAW <arm> <simarm>')."""
import sys, json, os
R = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/res'
base = lambda a: a[1:] if a.startswith('t') else a


def J(a):
    f = f'{R}/j_{a}.json'
    return json.load(open(f)) if os.path.exists(f) else None


def twin_ok(j):
    t = j['twin']; return t['aw']['hi'] < 0 and t['kept3']['lo'] > -0.5


if __name__ == '__main__':
    mode, arms = sys.argv[1], sys.argv[2:]
    if mode == 'twin':
        ok = sorted({base(a) for a in arms if J(a) and twin_ok(J(a))}, key=lambda s: min(J(a)['twin']['aw']['d'] for a in arms if base(a) == s and J(a)))
        if not ok: ok = sorted({base(a) for a in arms if J(a)}, key=lambda s: min(J(a)['twin']['aw']['d'] for a in arms if base(a) == s and J(a)))[:2]
        print(' '.join(ok[:4]))
    else:
        L = []; best = None
        for a in arms:
            j = J(a); js = J(base(a)) if base(a) != a else j
            if j is None: continue
            t = j['twin']; why = []
            if not twin_ok(j): why.append(f"twin AW hi {t['aw']['hi']:+.2f} / kept3 lo {t['kept3']['lo']:+.2f}")
            if js is None or not js.get('sim'): why.append('no sim'); sw = None
            else:
                worst = None
                for st in ('E', 'S'):
                    for dom, c in js['sim'][st].items():
                        if dom == 'ALL': continue
                        k3lo, awhi = c['kept3'][1], c['aw'][2]
                        bad = k3lo <= -2 or (dom != 'long' and awhi >= 2)
                        if bad: why.append(f'{dom} {st} kept3 lo {k3lo:+.2f} AW hi {awhi:+.2f}')
                        if dom != 'long' and (worst is None or k3lo < worst[2]): worst = (dom, st, k3lo, awhi)
                sw = worst
            ok = not why
            L.append(f"{a}: {'PASS' if ok else 'fail'} | twin kept3 {t['kept3']['d']:+.2f} [{t['kept3']['lo']:+.2f},{t['kept3']['hi']:+.2f}] AW {t['aw']['d']:+.2f} [{t['aw']['lo']:+.2f},{t['aw']['hi']:+.2f}]"
                     + (f" | sim worst kept3 {sw}" if sw else '') + (f" | {'; '.join(why)}" if why else ''))
            if ok and (best is None or t['aw']['d'] < J(best)['twin']['aw']['d']): best = a
        if best is None:
            cand = [a for a in arms if J(a) and J(base(a)) and J(base(a)).get('sim')]
            draw = min(cand, key=lambda a: J(a)['twin']['aw']['d']) if cand else arms[0]
        else: draw = best
        L.append(f'BEST {best or "NONE"}'); L.append(f'DRAW {draw} {base(draw)}')
        open(f'{R}/pick34.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

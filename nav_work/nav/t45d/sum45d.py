"""t45d/sum45d.py (from t45c/sum45c.py; + T45c h4 reference; SUB=R real-still windows only / E all windows, hold emulated)
t45c/sum45c.py (from t45b/sum45b.py; + T45b v1 reference) (copy of t45/sum45g.py; + TILE, T45 g2 reference, depth split of right/wrong) SFX [DRAW]: tables for the grow test (out/TAG.grow45SFX.jsonl) vs the diag45 baselines on the same cases.
Groups: tuning (s217+s218), held-out s233, pooled. LOOK = candidate grow test; COMB = look procedure (candidate 'ok' OR a verified
full-frame mover touching the candidate). Writes res/t45SFX.md, prints the pass-rule lines. DRAW=1: pictures of every wrong verdict on
real targets (fix Tm, synT not ok) and every false 'move' (synS / wrong fix 'ok', full-frame false movers; capped) -> draw/."""
import sys, os, json, subprocess, numpy as np
from collections import Counter, defaultdict
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D45 = f'{N}/diag45/out'
SFX = sys.argv[1] if len(sys.argv) > 1 else ''; SUB = os.environ.get('SUB', 'E'); VETO = int(os.environ.get('VETO', '1')); DRAW = len(sys.argv) > 2 and sys.argv[2] == '1'
TAGS = ['t42v_l_s217', 't42v_l_s218', 't42v_l_s233']; GROUPS = dict(tuning=TAGS[:2], heldout=TAGS[2:], pooled=TAGS)


def dbin(z): return '<0.6' if z < 0.6 else ('0.6-1.5' if z < 1.5 else ('1.5-3' if z < 3 else '>3'))


def load():
    R = []
    for t in TAGS:
        f = f'{N}/t45d/out/{t}.g45d{SFX}.jsonl'
        if not os.path.exists(f): continue
        cs = json.load(open(f'{D45}/{t}.cases45.json'))['cases']
        dz = np.load(f'{D45}/{t}.depth45.npz'); DEP = dict(zip(dz['idx'].tolist(), dz['dep']))
        base = {}
        for l in open(f'{D45}/{t}.look45.jsonl'): q = json.loads(l); base[q['ci']] = q['dec']
        t45 = {}
        for l in open(f'{N}/t45/out/{t}.grow45.fin.jsonl'):
            q = json.loads(l); fh = any(x.get('cand') for x in (q.get('full') or {}).get('regs', []) if x['t'] <= 0.5 + 1e-6)
            t45[q['ci']] = 'ok' if (q['dec']['G5'] == 'ok' or fh) else q['dec']['G5']
        t45b = {}
        for l in open(f'{N}/t45b/out/{t}.g45b.fin.jsonl'):
            q = json.loads(l); fh = any(x.get('cand') for x in (q.get('full') or {}).get('regs', []) if x['t'] <= 0.5 + 1e-6)
            t45b[q['ci']] = 'ok' if (q['dec']['G5'] == 'ok' or fh) else q['dec']['G5']
        t45c = {}
        for l in open(f'{N}/t45c/out/{t}.g45c.fin.jsonl'):
            q = json.loads(l); fh = any(x.get('cand') for x in (q.get('full') or {}).get('regs', []) if x['t'] <= 0.5 + 1e-6)
            t45c[q['ci']] = 'ok' if (q['dec']['G5'] == 'ok' or fh) else q['dec']['G5']
        fb = defaultdict(dict)
        for l in open(f'{D45}/{t}.full45.jsonl'):
            q = json.loads(l)
            if q['s'] == 1: fb[q['ci']][q['L']] = q
        for l in open(f):
            r = json.loads(l); c = cs[r['ci']]; r['tag'] = t
            r['cls'] = {'synT': 'synT', 'synS': 'synS'}.get(c['kind']) or ('fixTm' if c['lab'] == 'Tm' else
                       ('fixFunk' if c['lab'] == 'F' and c.get('res') in ('unk', 'timeout') else ('fixF' if c['lab'] == 'F' else 'fixO')))
            r['wrongF'] = c['kind'] == 'fix' and c['lab'] == 'F'
            p = list(c['pts'].values())[0] if c['pts'] else None; dd = DEP.get(c['i0'])
            r['depth'] = float(dd[int(np.clip(p[1] / 4, 0, 159)), int(np.clip(p[0] / 4, 0, 89))]) if (dd is not None and p) else None
            r['dep_map'] = dd; r['base'] = dict(base.get(r['ci'], {}), T45=t45.get(r['ci']), T45b=t45b.get(r['ci']), T45c=t45c.get(r['ci'])); r['fb'] = fb.get(r['ci'], {})
            for W in ('G5', 'G10'):
                d = r['dec'][W]; tW = float(W[1:]) / 10
                fh = any(q.get('cand') for q in (r.get('full') or {}).get('regs', []) if q['t'] <= tW + 1e-6)
                r.setdefault('comb', {})[W] = 'ok' if (d == 'ok' or (fh and not (VETO and d == 'rej'))) else d
            if SUB == 'R' and not (r.get('real') or {}).get('still'): continue
            R.append(r)
    return R


def cnt(rs, get):
    c = Counter(get(r) for r in rs); n = max(len(rs), 1)
    return c, n


def line(name, rs, get):
    c, n = cnt(rs, get)
    return f"| {name} | {len(rs)} | {c['ok']} ({100 * c['ok'] / n:.0f} %) | {c['rej']} ({100 * c['rej'] / n:.0f} %) | {c['unk']} | {c['none'] + c['timeout']} |"


def dstats(rs, W, base=False):
    """D windows: recall (target visible+moving) and false movers per window, near (< 0.6 m) false per window"""
    nw = nf = nn = nt = fd = 0; byd = defaultdict(lambda: [0, 0])
    for r in rs:
        if not r.get('dwin', r['cls'].startswith('fix')) and not base: continue
        if base:
            q = r['fb'].get(1.0 if W == 'D10' else 0.5)
            if q is None or not q['avail']: continue
            nw += 1; nf += sum(x['false'] for x in q['regs'] if x.get('rel') == 'move' or base == 'A')
            if q['tgt']: nt += 1; fd += int(q['found'] if base == 'A' else q['found_r']); byd[dbin(q['dist'])][0] += 1; byd[dbin(q['dist'])][1] += int(q['found'] if base == 'A' else q['found_r'])
            continue
        if 'full' not in r: continue
        q = r['full']['res'][W]
        if not q['avail']: continue
        nw += 1; nf += q['nfalse']
        dm = r['dep_map']
        for g in r['full']['regs']:
            if g['false'] and g['t'] <= float(W[1:]) / 10 + 1e-6 and dm is not None and float(dm[int(np.clip(g['cy'] / 4, 0, 159)), int(np.clip(g['cx'] / 4, 0, 89))]) < 0.6: nn += 1
        if q['tgt']: nt += 1; fd += int(q['found']); b = dbin(q['dist'] or 9); byd[b][0] += 1; byd[b][1] += int(q['found'])
    return dict(nw=nw, fpw=nf / max(nw, 1), near=nn / max(nw, 1), nt=nt, found=fd, rec=100 * fd / max(nt, 1), byd=dict(byd))


def main():
    R = load(); out = [f'# T45d saccade-and-hold test results ({SFX}, subset {SUB}: ' + ('REAL-STILL windows (camera truth < 1 mm, < 0.5 deg over 0.5 s)' if SUB == 'R' else 'ALL windows, hold EMULATED (low sensor rotation sub-windows)') + '), diag45 cases\n']
    rule = {}
    for g, tags in GROUPS.items():
        rs = [r for r in R if r['tag'] in tags]
        if not rs: continue
        out.append(f'\n## {g} ({", ".join(t[-4:] for t in tags)})\n')
        out.append('| set / variant | n | ok (move) | rej (still) | unk | none |\n|---|---|---|---|---|---|')
        for cls, name in (('synT', 'synthetic movers'), ('fixTm', 'real moving-target fixations'), ('fixFunk', 'wrong cand. ended cannot-tell'),
                          ('synS', 'still colour-edge points')):
            sub = [r for r in rs if r['cls'] == cls]
            for W in ('G5', 'G10'):
                out.append(line(f'{name} LOOK {W}', sub, lambda r: r['dec'][W]))
                out.append(line(f'{name} COMB {W}', sub, lambda r: r['comb'][W]))
            for W in ('G5', 'G10'): out.append(line(f'{name} TILE {W}', sub, lambda r: r['tile'][W]))
            for b in ('E4', 'R4', 'T45', 'T45b', 'T45c'):
                out.append(line(f'{name} base {b}', sub, lambda r: r['base'].get(b)))
        sub = [r for r in rs if r['wrongF']]
        for W in ('G5', 'G10'): out.append(line(f'all wrong fixations COMB {W}', sub, lambda r: r['comb'][W]))
        out.append('\n### still points by depth: move (bad) / still (good) / n\n\n| depth | n | LOOK G5 | COMB G5 | LOOK G10 | COMB G10 | E4 | R4 | T45 | T45b | T45c |\n|---|---|---|---|---|---|---|---|---|---|---|')
        S = [r for r in rs if r['cls'] == 'synS' and r['depth'] is not None]
        for b in ('<0.6', '0.6-1.5', '1.5-3', '>3'):
            sb = [r for r in S if dbin(r['depth']) == b]
            f = lambda get: f"{sum(get(r) == 'ok' for r in sb)} / {sum(get(r) == 'rej' for r in sb)}"
            out.append(f"| {b} | {len(sb)} | {f(lambda r: r['dec']['G5'])} | {f(lambda r: r['comb']['G5'])} | {f(lambda r: r['dec']['G10'])} | {f(lambda r: r['comb']['G10'])} | "
                       f"{f(lambda r: r['base'].get('E4'))} | {f(lambda r: r['base'].get('R4'))} | {f(lambda r: r['base'].get('T45'))} | {f(lambda r: r['base'].get('T45b'))} | {f(lambda r: r['base'].get('T45c'))} |")
        out.append('\n### move share by depth (synT + real Tm: right, higher = better; synS + all wrong fixations: wrong, lower = better)\n\n| depth | right n | COMB G5 | COMB G10 | E4 | R4 | T45 | T45b | T45c | wrong n | COMB G5 | COMB G10 | E4 | R4 | T45 | T45b | T45c |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for b in ('<0.6', '0.6-1.5', '1.5-3', '>3'):
            ri = [r for r in rs if r['cls'] in ('synT', 'fixTm') and r['depth'] is not None and dbin(r['depth']) == b]
            wr = [r for r in rs if (r['cls'] == 'synS' or r['wrongF']) and r['depth'] is not None and dbin(r['depth']) == b]
            pf = lambda xs, get: f"{100 * sum(get(r) == 'ok' for r in xs) / max(len(xs), 1):.0f}"
            cells = lambda xs: ' | '.join(pf(xs, g) for g in (lambda r: r['comb']['G5'], lambda r: r['comb']['G10'], lambda r: r['base'].get('E4'), lambda r: r['base'].get('R4'), lambda r: r['base'].get('T45'), lambda r: r['base'].get('T45b'), lambda r: r['base'].get('T45c')))
            out.append(f"| {b} | {len(ri)} | {cells(ri)} | {len(wr)} | {cells(wr)} |")
        out.append('\n### full-frame search (D windows)\n\n| variant | L | windows | recall | false / window | near false / window | recall by dist <0.6 / 0.6-1.5 / 1.5-3 / >3 |\n|---|---|---|---|---|---|---|')
        for W in ('D5', 'D10'):
            for nm, d in (('t45d', dstats(rs, W)), ('diag45 DA', dstats(rs, W, 'A')), ('diag45 DR', dstats(rs, W, 'R'))):
                bd = ' / '.join(f"{d['byd'].get(b, [0, 0])[1]}/{d['byd'].get(b, [0, 0])[0]}" for b in ('<0.6', '0.6-1.5', '1.5-3', '>3'))
                out.append(f"| {nm} | {W} | {d['nw']} | {d['found']}/{d['nt']} ({d['rec']:.0f} %) | {d['fpw']:.2f} | {d['near']:.2f} | {bd} |")
        hc = [r for r in rs if r.get('hw')]
        for W in ('G5', 'G10'):
            out.append(f"\nhold coverage {W}: windows with >= 6 hold frames {sum(r['hw'][W]['nf'] >= 6 for r in hc)} / {len(hc)}, median hold s {np.median([r['hw'][W]['hold_t'] for r in hc]):.2f}, median verdict time s {np.median([r['hw'][W]['tl'] for r in hc]):.2f}")
        ms = [r['ms'] for r in rs if r.get('ms')]; fm = [r['full']['ms'] for r in rs if r.get('full') and r['full'].get('ms')]
        out.append(f"\nms per frame (M1 Python, 1 thread, median / p90): candidate look {np.median(ms):.1f} / {np.percentile(ms, 90):.1f}; "
                   f"full-frame search incl. flows {np.median(fm):.1f} / {np.percentile(fm, 90):.1f}")
        # rule numbers (COMB, window W chosen = G5 / D5 unless RULEW says otherwise)
        W = os.environ.get('RULEW', 'G5'); DW = 'D' + W[1:]
        T_ = [r for r in rs if r['cls'] == 'synT']; Fu = [r for r in rs if r['cls'] == 'fixFunk']; S_ = [r for r in rs if r['cls'] == 'synS']
        Sn = [r for r in S_ if r['depth'] is not None and r['depth'] < 0.6]; d = dstats(rs, DW)
        pc = lambda xs, v, k='comb': 100 * sum(r[k][W] == v for r in xs) / max(len(xs), 1)
        rule[g] = dict(synT_ok=pc(T_, 'ok'), synT_still=pc(T_, 'rej'), wrong_move=pc(Fu, 'ok'), still_move=pc(S_, 'ok'), near_move=pc(Sn, 'ok'),
                       recall=d['rec'], fpw=d['fpw'], ms_cand=float(np.median(ms)), ms_full=float(np.median(fm)))
    out.append('\n## rule numbers (COMB, ' + os.environ.get('RULEW', 'G5') + ')\n')
    for g, v in rule.items(): out.append(f'- {g}: ' + ', '.join(f'{k} {x:.1f}' for k, x in v.items()))
    open(f'{N}/t45d/res/t45d{SFX}{SUB}.md', 'w').write('\n'.join(out) + '\n')
    for g, v in rule.items(): print(g, ' '.join(f'{k} {x:.1f}' for k, x in v.items()))
    if DRAW:
        W = os.environ.get('RULEW', 'G5'); specs = []
        for r in R:
            nm = f"{r['tag'][-4:]}_c{r['ci']}"
            if r['cls'] in ('synT', 'fixTm') and r['comb'][W] not in ('ok', 'none') and r.get('rows'): specs.append(f"{r['tag']}:{r['ci']}:T_{r['cls']}_{r['comb'][W]}_{'R' if r['real']['still'] else 'E'}_{nm}")
            if (r['cls'] == 'synS' or r['wrongF']) and r['comb'][W] == 'ok' and r.get('rows'): specs.append(f"{r['tag']}:{r['ci']}:Fmove_{r['cls']}_{'R' if r['real']['still'] else 'E'}_{nm}")
        nd = 0
        for r in R:
            if r.get('dwin') and r.get('full') and r['full']['res']['D' + W[1:]]['nfalse'] > 0 and r.get('rows') and nd < 60:
                specs.append(f"{r['tag']}:{r['ci']}:Dfalse_{r['tag'][-4:]}_c{r['ci']}"); nd += 1
        for i in range(0, len(specs), 40):
            subprocess.run([sys.executable, f'{N}/t45d/draw45d.py', SFX, W] + specs[i:i + 40], check=True, stdout=subprocess.DEVNULL)
        print('pictures', len(specs))


if __name__ == '__main__':
    main()

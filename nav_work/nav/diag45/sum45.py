"""diag45/sum45.py: tables (res/diag45.md, res/cases45.tsv) and pictures (draw/) from out/*.look45.jsonl, *.full45.jsonl (design 055 diag45).
DRAW=0 skips pictures. Prints a short summary."""
import sys, os, json, numpy as np, cv2
from collections import Counter, defaultdict
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44')
import render44 as R4
D45 = f'{N}/diag45'; TAGS = ['t42v_l_s217', 't42v_l_s218', 't42v_l_s233']; DRAW = os.environ.get('DRAW', '1') != '0'
VAR = ['GT8_4', 'GT8_2', 'GT8_L', 'GT15_L', 'G8_4', 'G8_2', 'G8_L', 'G15_4', 'G15_L', 'E4', 'T4', 'F4', 'R4', 'TM4', 'E2', 'C2', 'EL', 'EB', 'TL', 'FL', 'RL', 'RB', 'CL', 'CB', 'TML']
VDOC = dict(GT8_4='truth-mask candidate, each frame vs 0.48 s earlier, online rule', GT8_2='same 0..2 s', GT8_L='same 0..4 s', GT15_L='truth mask vs 0.9 s earlier, 0..4 s', G8_4='E4 but each frame vs the frame 0.48 s earlier (long baseline), online rule', G8_2='same 0..2 s', G8_L='same 0..4 s', G15_4='vs 0.9 s earlier, online rule', G15_L='vs 0.9 s earlier, 0..4 s', E4='online replica (half, emulated pose, 4 still frames / 1.6 s)', T4='E4 with TRUE pose', F4='E4 at full res',
            R4='rel43b relative test, online window', TM4='E4 with the seg truth mask as candidate', E2='E4 rule over 0..2 s',
            C2='combined (rel verdict if any, else full-res) 0..2 s', EL='half res 0..4 s', EB='half res -4..+4 s', TL='true pose 0..4 s',
            FL='full res 0..4 s', RL='rel 0..4 s', RB='rel -4..+4 s', CL='combined 0..4 s', CB='combined -4..+4 s', TML='truth mask 0..4 s')
L, F, P, DEP, SEG = [], [], {}, {}, {}
for t in TAGS:
    if not os.path.exists(f'{D45}/out/{t}.look45.jsonl'): continue
    P[t] = np.load(f'{D45}/out/{t}.pose45.npz'); SEG[t] = dict(np.load(f'{N}/seg44/seg/{t}.seg44.npz'))
    dz = np.load(f'{D45}/out/{t}.depth45.npz'); DEP[t] = dict(zip(dz['idx'].tolist(), dz['dep']))
    gb = {}
    if os.path.exists(f'{D45}/out/{t}.look45b.jsonl'):
        for l in open(f'{D45}/out/{t}.look45b.jsonl'): q = json.loads(l); gb[q['ci']] = q['dec']
    if os.path.exists(f'{D45}/out/{t}.look45c.jsonl'):
        for l in open(f'{D45}/out/{t}.look45c.jsonl'): q = json.loads(l); gb.setdefault(q['ci'], {}).update(q['dec'])
    for l in open(f'{D45}/out/{t}.look45.jsonl'):
        r = json.loads(l); r['tag'] = t; r['dec'].update(gb.get(r['ci'], {})); L.append(r)
    if os.path.exists(f'{D45}/out/{t}.full45.jsonl'):
        for l in open(f'{D45}/out/{t}.full45.jsonl'): r = json.loads(l); r['tag'] = t; F.append(r)


def depth_at(r):
    rw = next((x for x in r['rows'] if x['k'] >= r['i0']), r['rows'][0]); d = DEP[r['tag']].get(r['i0'])
    if d is None: return None
    u, v = rw['u'], rw['v']
    if not (0 <= u < 360 and 0 <= v < 640): return None
    return float(d[int(v / 4), int(u / 4)])


def dbin(z):
    if z is None: return 'n/a'
    return '<0.6' if z < 0.6 else ('0.6-1.5' if z < 1.5 else ('1.5-3' if z < 3 else '>3'))


def win_rows(r):
    """still frames of the online window (birth .. decision / 1.6 s)"""
    Z = P[r['tag']]; T = Z['sim_t']; t0 = r['t0']; t1 = r.get('t1', t0 + 1.6)
    return [x for x in r['rows'] if r['i0'] <= x['k'] and T[x['k']] <= max(t1, t0 + 0.3) + 1e-6 and x['we'] < 20] or \
           [x for x in r['rows'] if r['i0'] <= x['k'] and T[x['k']] <= t0 + 1.6 + 1e-6]


def blocker(r):
    Z = P[r['tag']]; W = win_rows(r); ks = [x['k'] for x in W]
    if not ks: return 'other', []
    npx = Z['npx'][ks].astype(float); hull = Z['hull'][ks]; sp = Z['tspeed'][ks]; dist = float(np.median(Z['dist'][ks]))
    occ = np.where(hull > 50, npx / np.maximum(hull, 1), np.nan)
    fl = []
    out = np.mean([(not (0 <= x['u'] < 360 and 0 <= x['v'] < 640)) or Z['hull'][x['k']] <= 50 for x in W]) >= 0.5
    if out: fl.append('left_view')
    occm = float(np.nanmedian(occ)) if np.isfinite(occ).any() else 1.0
    if np.mean((npx < 40) & (hull > 50)) >= 0.5 or occm < 0.4: fl.append('occluded')
    if np.mean(sp < 0.05) >= 0.5: fl.append('stopped')
    if r['kind'] == 'fix' and r.get('onl_ev') is not None and all(e is None for e in r['onl_ev']): fl.append('no_online_mask')
    bord = np.mean([(lambda b: b[0] <= 1 or b[2] >= 358 or b[1] <= 1 or b[3] >= 638)(SEG[r['tag']]['mb'][k]) for k in ks if Z['npx'][k] > 0] or [0])
    if bord >= 0.5: fl.append('border_cut')
    dins = [x.get('din') for x in W if x.get('din') is not None]
    if (dins and np.mean(np.array(dins) < 0) >= 0.5) or (not dins and np.mean(npx < 40) >= 0.5): fl.append('lock_off_target')
    if dist < 0.6: fl.append('near')
    if dist > 3.0 or np.median(npx) < 300: fl.append('far_small')
    din = [x.get('din') for x in W if x.get('din') is not None]
    if din and np.median(din) > 15 and np.median(npx) > 4000: fl.append('uniform_face')
    d = r['dec']
    if d['E4'] != 'ok' and (d['EL'] == 'ok' or d['FL'] == 'ok'): fl.append('longer_decides')
    if d['E4'] != 'ok' and (d.get('G8_4') == 'ok' or d.get('G8_2') == 'ok' or d.get('R4') == 'ok'): fl.append('long_baseline_decides')
    for c in ('left_view', 'occluded', 'stopped', 'border_cut', 'lock_off_target', 'no_online_mask', 'near', 'far_small', 'uniform_face'):
        if c in fl: return c, fl
    return ('window_short' if 'longer_decides' in fl else ('baseline_short' if 'long_baseline_decides' in fl else 'other')), fl


md = ['# diag45 — T42 fixation verdict diagnosis (offline, t42v_l_s217/218/233, 2026-12-18)', '',
      'Variants: ' + '; '.join(f'{k} = {v}' for k, v in VDOC.items()) + '.',
      'Decision codes: ok = move (confirm), rej = still (reject), unk = cannot tell, timeout = < 2 still frames in 1.6 s, none = no still frame.', '']
fix = [r for r in L if r['kind'] == 'fix']
md += ['## Replica check (fix cases): online verdict vs E4', '']
cm = Counter((r['res'], r['dec']['E4']) for r in fix)
md += [f'agree {sum(v for (a, b), v in cm.items() if a == b)} / {len(fix)}; pairs (online, E4): ' + ', '.join(f'{a}->{b} {v}' for (a, b), v in sorted(cm.items())), '']
md += ['Labels of fixations (lock point vs seg mask at the first lock frame, rule L): ' + ', '.join(f'{k} {v}' for k, v in sorted(Counter(r['lab'] for r in fix).items())), '']


def vtable(rows, title, good):
    out = [f'### {title} (n={len(rows)}; good = {good})', '', '| variant | ok (move) | rej (still) | unk | timeout/none |', '|---|---|---|---|---|']
    if rows and 'res' in rows[0] and rows[0]['kind'] == 'fix':
        c = Counter(r['res'] for r in rows); out.append(f"| ONLINE | {c['ok']} | {c['rej']} | {c['unk']} | {c['timeout'] + c['replaced']} |")
    for v in VAR:
        c = Counter(r['dec'].get(v) for r in rows)
        if None in c and len(c) == 1: continue
        out.append(f"| {v} | {c['ok']} | {c['rej']} | {c['unk']} | {c['timeout'] + c['none']} |")
    return out + ['']


# ---- A + B on real target fixations
RT = [r for r in fix if r['lab'] in ('Tm', 'Ts')]
md += ['## A. Real-target fixations (Tm moving, Ts stopped-held) — blocker per case', '',
       '| tag | case | lab | online | E4 | EL | EB | FL | R4 | RL | CL | CB | TM4 | TML | G8_4 | G8_2 | dist m | blocker | flags |', '|' + '---|' * 19]
tsv = []
for r in RT:
    b, fl = blocker(r); r['blk'] = b; r['flags'] = fl; d = r['dec']; Z = P[r['tag']]
    ks = [x['k'] for x in win_rows(r)] or [r['i0']]
    md.append(f"| {r['tag'][-4:]} | {r['ci']} | {r['lab']} | {r['res']} | {d['E4']} | {d['EL']} | {d['EB']} | {d['FL']} | {d['R4']} | {d['RL']} | {d['CL']} | {d['CB']} | {d['TM4']} | {d['TML']} | {d.get('G8_4')} | {d.get('G8_2')} | {np.median(Z['dist'][ks]):.2f} | {b if r['res'] != 'ok' else '-'} | {','.join(fl)} |")
md += [''] + vtable([r for r in RT if r['lab'] == 'Tm'], 'B. real MOVING-target fixations', 'ok')
md += vtable([r for r in RT if r['lab'] == 'Tm' and r['res'] != 'ok'], 'B. real moving-target fixations ended still / cannot-tell online', 'ok')
syT = [r for r in L if r['kind'] == 'synT']
for r in syT: r['blk'], r['flags'] = blocker(r)
md += vtable(syT, 'B. synthetic standing windows, candidate on the moving target', 'ok')
bad = [r for r in syT if r['dec']['E4'] != 'ok']
md += ['### A on synthetic target windows where E4 is not ok (n=%d): primary blocker' % len(bad), '',
       ', '.join(f'{k} {v}' for k, v in Counter(r['blk'] for r in bad).most_common()), '',
       'flags (any): ' + ', '.join(f'{k} {v}' for k, v in Counter(f for r in bad for f in r['flags']).most_common()), '']
rtb = [r for r in RT if r['lab'] == 'Tm' and r['res'] != 'ok']
md += ['### A on real moving-target fixations not confirmed online (n=%d): primary blocker' % len(rtb), '',
       ', '.join(f'{k} {v}' for k, v in Counter(r['blk'] for r in rtb).most_common()), '']
# by distance for synthetic target
md += ['### synthetic target: E4 / CL / TML ok-rate by target distance', '', '| dist | n | E4 ok | EL ok | CL ok | RL ok | TM4 ok | TML ok | G8_4 ok | GT8_4 ok | GT8_2 ok |', '|---|---|---|---|---|---|---|---|---|---|---|']
for bn in ('<0.6', '0.6-1.5', '1.5-3', '>3'):
    rr = [r for r in syT if dbin(float(P[r['tag']]['dist'][r['i0']])) == bn]
    if rr: md.append(f"| {bn} | {len(rr)} | " + ' | '.join(str(sum(r['dec'][v] == 'ok' for r in rr)) for v in ('E4', 'EL', 'CL', 'RL', 'TM4', 'TML', 'G8_4', 'GT8_4', 'GT8_2')) + ' |')
md.append('')

# ---- C wrong candidates
WF = [r for r in fix if r['lab'] == 'F']
for r in WF + [r for r in L if r['kind'] == 'synS']: r['dz'] = depth_at(r)
WU = [r for r in WF if r['res'] in ('unk', 'timeout')]
md += ['## C. Wrong candidates', ''] + vtable(WU, 'wrong fixations ended cannot-tell / timeout online', 'rej') + vtable(WF, 'all wrong fixations', 'rej')
md += ['### wrong cannot-tell by depth at the lock point: rej (good) / ok (bad) per variant', '', '| depth | n | ' + ' | '.join(f'{v} rej/ok' for v in ('E4', 'EL', 'FL', 'RL', 'CL', 'G8_4', 'G8_2')) + ' |', '|' + '---|' * 9]
for bn in ('<0.6', '0.6-1.5', '1.5-3', '>3', 'n/a'):
    rr = [r for r in WU if dbin(r['dz']) == bn]
    if rr: md.append(f"| {bn} | {len(rr)} | " + ' | '.join(f"{sum(r['dec'][v] == 'rej' for r in rr)}/{sum(r['dec'][v] == 'ok' for r in rr)}" for v in ('E4', 'EL', 'FL', 'RL', 'CL', 'G8_4', 'G8_2')) + ' |')
syS = [r for r in L if r['kind'] == 'synS']
md += [''] + vtable(syS, 'synthetic stationary colour-edge points (standing windows)', 'rej')
md += ['### synthetic stationary by depth: rej (good) / ok (bad)', '', '| depth | n | ' + ' | '.join(f'{v} rej/ok' for v in ('E4', 'EL', 'FL', 'RL', 'CL', 'G8_4', 'G8_2')) + ' |', '|' + '---|' * 9]
for bn in ('<0.6', '0.6-1.5', '1.5-3', '>3', 'n/a'):
    rr = [r for r in syS if dbin(r['dz']) == bn]
    if rr: md.append(f"| {bn} | {len(rr)} | " + ' | '.join(f"{sum(r['dec'][v] == 'rej' for r in rr)}/{sum(r['dec'][v] == 'ok' for r in rr)}" for v in ('E4', 'EL', 'FL', 'RL', 'CL', 'G8_4', 'G8_2')) + ' |')
md.append('')
ms = defaultdict(list)
for r in L:
    for k, v in (r.get('ms') or {}).items():
        if v is not None: ms[k].append(v)
md += ['ms per frame (median, M1 Python, loaded): ' + ', '.join(f'{k} {np.median(v):.1f}' for k, v in ms.items()), '']

# ---- D full-frame search
if F:
    md += ['## D. Full-frame mover search while standing (DA absolute regions, DR = regions kept by the rel43b relative test; half res s1 / full res s2)', '']
    md += ['### recall: target visible & moving (mask >= 40 px, speed >= 0.05) found, windows long enough for L', '',
           '| res | L s | n windows | DA found | DR found | false movers / window DA | DR | near (<0.6 m) false / window DA | DR |', '|---|---|---|---|---|---|---|---|---|']
    for s in (1, 2):
        for Lw in (0.5, 1.0, 1.6, 3.0):
            rr = [r for r in F if r['s'] == s and r['L'] == Lw and r['avail']]
            tg = [r for r in rr if r['tgt']]
            if not rr: continue
            fa = [sum(q['false'] for q in r['regs']) for r in rr]; fr_ = [sum(q['false'] and q.get('rel') == 'move' for q in r['regs']) for r in rr]
            na = [sum(q['false'] and q['dz'] is not None and q['dz'] < 0.6 for q in r['regs']) for r in rr]
            nr_ = [sum(q['false'] and q.get('rel') == 'move' and q['dz'] is not None and q['dz'] < 0.6 for q in r['regs']) for r in rr]
            md.append(f"| s{s} | {Lw} | {len(rr)} (tgt {len(tg)}) | {sum(r['found'] for r in tg)}/{len(tg)} | " +
                      (f"{sum(r['found_r'] for r in tg)}/{len(tg)}" if s == 1 else '-') +
                      f" | {np.mean(fa):.2f} | " + (f"{np.mean(fr_):.2f}" if s == 1 else '-') + f" | {np.mean(na):.2f} | " + (f"{np.mean(nr_):.2f}" if s == 1 else '-') + ' |')
    md += ['', '### recall by target distance (s1, longest available L per window)', '', '| dist | n | DA found | DR found |', '|---|---|---|---|']
    best = {}
    for r in F:
        if r['s'] == 1 and r['tgt'] and r['avail']:
            k = (r['tag'], r['ci'])
            if k not in best or r['L'] > best[k]['L']: best[k] = r
    for bn in ('<0.6', '0.6-1.5', '1.5-3', '>3'):
        rr = [r for r in best.values() if dbin(r['dist']) == bn]
        if rr: md.append(f"| {bn} | {len(rr)} | {sum(r['found'] for r in rr)} | {sum(r['found_r'] for r in rr)} |")
    md += ['', '### (3) candidate rejection by the full-frame result (fix windows, s1, longest available L)', '',
           '| candidate | n | rejected DA (no region on it, a region elsewhere) | rejected DR | region on candidate DA |', '|---|---|---|---|---|']
    bf = {}
    for r in F:
        if r['s'] == 1 and r['kind'] == 'fix':
            k = (r['tag'], r['ci'])
            if k not in bf or (r['avail'] and r['L'] > bf[k]['L']): bf[k] = r
    for lab in ('F', 'Tm', 'Ts', 'Tx', 'Th', 'U'):
        rr = [r for r in bf.values() if r['lab'] == lab]
        if rr: md.append(f"| {lab} | {len(rr)} | {sum(bool(r.get('cand_rej')) for r in rr)} | {sum(bool(r.get('cand_rej_r')) for r in rr)} | {sum(bool(r.get('cand_hit')) for r in rr)} |")
    md += ['', 'ms per frame pair (registration + tile motion, median): ' + ', '.join(f"s{s} {np.median([r['ms'] for r in F if r['s'] == s and r['ms']]):.1f}" for s in (1, 2)), '']

open(f'{D45}/res/diag45.md', 'w').write('\n'.join(md) + '\n')
with open(f'{D45}/res/cases45.tsv', 'w') as f:
    f.write('tag\tci\tkind\tlab\tonline\t' + '\t'.join(VAR) + '\tblocker\tflags\n')
    for r in L:
        f.write(f"{r['tag']}\t{r['ci']}\t{r['kind']}\t{r['lab']}\t{r.get('res')}\t" + '\t'.join(str(r['dec'].get(v)) for v in VAR) + f"\t{r.get('blk', '')}\t{','.join(r.get('flags', []))}\n")

# ---- pictures
def frame(tag, k): return cv2.imread(f'{N}/t34/runs/{tag}_frames/{k:06d}.jpg')


def panel(r, k, text, regs=None, s=1):
    a = frame(r['tag'], k); b = a.copy(); S = SEG[r['tag']]
    if S['npx'][k] > 0:
        m = R4.mask_of(S, k).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(b, cs, -1, (0, 255, 0), 2)
    rw = next((x for x in r.get('rows', []) if x['k'] == k), None)
    if rw is not None:
        cv2.circle(b, (int(rw['u']), int(rw['v'])), int(max(6, rw.get('r', 12))), (255, 0, 255), 2)
        cv2.drawMarker(b, (int(rw['u']), int(rw['v'])), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    for q in regs or []:
        col = (0, 0, 255) if q['false'] else (0, 255, 255)
        h = int(8 * q['nt'] ** 0.5) + 6
        cv2.rectangle(b, (q['cx'] - h, q['cy'] - h), (q['cx'] + h, q['cy'] + h), col, 2)
        cv2.putText(b, f"{q.get('rel') or '-'} {q['dz']}", (q['cx'] - h, max(12, q['cy'] - h - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    im = np.hstack([a, b]); im = cv2.resize(im, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    y = 16
    for ln in text:
        cv2.putText(im, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3); cv2.putText(im, ln, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1); y += 16
    return im


drawn = []
if DRAW:
    os.makedirs(f'{D45}/draw', exist_ok=True)
    todo = [r for r in RT if r['res'] != 'ok'] + [r for r in syT if r['dec']['E4'] != 'ok']
    for r in todo:
        W = win_rows(r); k = (W[len(W) // 2]['k'] if W else r['i0']); Z = P[r['tag']]; d = r['dec']
        txt = [f"{r['kind']} {r['lab']} online {r.get('res', '-')}  E4 {d['E4']} EL {d['EL']} RL {d['RL']} TM4 {d['TM4']} G8_4 {d.get('G8_4')}",
               f"dist {Z['dist'][k]:.2f} m  speed {Z['tspeed'][k]:.2f}  npx {int(Z['npx'][k])}  turn {Z['we'][k]:.0f}",
               f"blocker {r.get('blk')}  {','.join(r.get('flags', []))}"]
        fn = f"{D45}/draw/T_{r['kind']}_{r['tag'][-4:]}_c{r['ci']}_k{k}.jpg"; cv2.imwrite(fn, panel(r, k, txt), [cv2.IMWRITE_JPEG_QUALITY, 80]); drawn.append(fn)
    # D: missed targets and false movers (s1, longest available L)
    bestw = {}
    for r in F:
        if r['s'] == 1 and r['avail']:
            kk = (r['tag'], r['ci'])
            if kk not in bestw or r['L'] > bestw[kk]['L']: bestw[kk] = r
    miss = [r for r in bestw.values() if r['tgt'] and not r['found']]
    fals = [r for r in bestw.values() if any(q['false'] for q in r['regs'])]
    for nm, rr in (('Dmiss', miss), ('Dfalse', fals[:30])):
        for r in rr:
            Z = P[r['tag']]; k = r['kl']
            txt = [f"{nm} {r['kind']} {r['lab']} L {r['L']} pairs {r['npairs']}  found {r['found']}/{r['found_r']}",
                   f"dist {Z['dist'][k]:.2f} speed {Z['tspeed'][k]:.2f} npx {int(Z['npx'][k])}  regions {len(r['regs'])} false {sum(q['false'] for q in r['regs'])}",
                   'red = false mover, yellow = on target; label rel verdict + depth m']
            fn = f"{D45}/draw/{nm}_{r['tag'][-4:]}_c{r['ci']}_k{k}.jpg"; cv2.imwrite(fn, panel(dict(r, rows=[]), k, txt, r['regs']), [cv2.IMWRITE_JPEG_QUALITY, 80]); drawn.append(fn)
print('cases', len(L), 'fix', len(fix), 'RT', len(RT), 'synT', len(syT), 'synS', len(syS), 'WU', len(WU), 'full rows', len(F), 'drawn', len(drawn))

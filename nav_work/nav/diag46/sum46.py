"""diag46/sum46.py: classify failed synT windows / still points judged 'move' (W5 = 0.5 s, sensor pose; truth pose alongside).
-> res/diag46.md, res/win46.tsv (per window), prints the summary."""
import json, numpy as np, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav/diag46'
TAGS = ['t42v_l_s217', 't42v_l_s218', 't42v_l_s233']
CAM_T, CAM_R = 1.0, 0.5   # mm, deg: 'camera still'


def load(sfx):
    out = []
    for t in TAGS:
        for l in open(f'{N}/out/{t}.d46{sfx}.jsonl'):
            r = json.loads(l); r['tag'] = t; out.append(r)
    return out


A = load(''); TR = {(r['tag'], r['ci']): r for r in load('.tru')}
import os
AA = {(r['tag'], r['ci']): r for r in load('.aa')} if os.path.exists(f'{N}/out/{TAGS[-1]}.d46.aa.jsonl') else {}


def still(c): return c['dC'] < CAM_T and c['dR'] < CAM_R


def cls_T(r, W='W5'):
    """failed mover window -> (class, sub)"""
    if 'res' not in r: return 'd', r.get('why', 'nowin')
    c = r['cam'][W]; t = r['tgt'][W]; s = r['res'][W]; o = s['own']; q = s['ora']
    if t['own'] < 2 and abs(t['zoom']) < 2: return 'b', 'own<2px'
    hidden = t['vis'] < 0.3 or t['npxmin'] < 40
    if q['v'] == 'ok':   # a perfect (truth) region would have said 'move' -> the candidate region measurement failed
        fl = [x for x in r['fl'] if x['t'] <= float(W[1:]) / 10 + 1e-6]
        ov = np.mean([x['ov'] for x in fl]) if fl else 0
        pur = np.mean([x['zpure'] / max(x['zt'], 1) for x in fl]) if fl else 0
        if ov < 0.5: return 'c', 'region off target'
        if pur < 0.5: return 'c', 'tile dilution'
        return 'c', 'region/test other'
    if not still(c):
        if o.get('why') == 'short' or c['nallow'] < c['nf'] - 1: return 'a', 'turn: frames dropped'
        if o.get('thr') and o.get('At') is not None and o['At'] < o['thr']: return 'a', 'allowance > growth'
        return 'a', 'parallax/ambiguous'
    if t['own'] > 100 or abs(t['zoom']) > 50: return 'c', 'near/fast target: flow + whole-image fit fail'
    if hidden: return 'c', 'occluded / out of view'
    if t['border']: return 'c', 'border-cut'
    if q.get('At') is not None and q['At'] < 0.5 * t['own']: return 'c', 'flow underestimates'
    return 'd', str(o.get('why'))


def pct(a, p): return round(float(np.percentile(a, p)), 2) if len(a) else None


L = ['# diag46: why T45c misses synthetic movers while standing (W = 0.5 s, chosen h4 G5)', '']
syT = [r for r in A if r['kind'] == 'synT']; syS = [r for r in A if r['kind'] == 'synS']
ok = lambda r, W='W5': 'res' in r and r['res'][W]['comb'] == 'ok'
for name, R in (('synT', syT), ('synS', syS)):
    cam = [r['cam']['W5'] for r in R if 'cam' in r]
    L += [f'## camera truth in the window, {name} (n {len(cam)}; 0.5 s)', '',
          '| quantity | median | p75 | p90 | max |', '|---|---|---|---|---|']
    for k, lab in (('dC', 'camera translation start-end mm'), ('dCmax', 'camera translation max mm'), ('lin', 'off-line residual mm'),
                   ('dTr', 'trunk translation mm'), ('dCf', 'camera transl. with head frozen mm'), ('dR', 'camera rotation deg'),
                   ('dRf', 'camera rotation head frozen deg'), ('head', 'head joint range deg'), ('wtmax', 'max turn rate deg/s'),
                   ('semax', 'sensor transl. error mm')):
        a = [c[k] for c in cam]; L.append(f'| {lab} | {pct(a, 50)} | {pct(a, 75)} | {pct(a, 90)} | {pct(a, 100)} |')
    ns = sum(still(c) for c in cam)
    L += ['', f'camera still (< {CAM_T} mm and < {CAM_R} deg): {ns}/{len(cam)}; frames dropped (turn > 20 deg/s): '
          f'{sum(c["nallow"] < c["nf"] for c in cam)}/{len(cam)}; since stop median {pct([r["cam"]["since_stop"] for r in R if "cam" in r], 50)} s', '']
L += ['## target truth image motion (synT, full-res portrait px)', '', '| quantity | 0.5 s median | p25 | p10 | 1.0 s median |', '|---|---|---|---|---|']
for k, lab in (('own', 'own image motion (3D, end camera)'), ('zoom', 'own outline scale change'), ('cshift', 'mask centroid shift'),
               ('camv', 'camera-induced shift at target'), ('par', 'camera translation parallax at target'), ('vis', 'visible fraction'),
               ('depth', 'depth m'), ('pure0', 'target-pure 16px tiles'), ('cosep', '|cos| own vs epipolar')):
    g = lambda W: [r['tgt'][W][k] for r in syT if 'tgt' in r and r['tgt'][W].get(k) is not None]
    L.append(f'| {lab} | {pct(g("W5"), 50)} | {pct(g("W5"), 25)} | {pct(g("W5"), 10)} | {pct(g("W10"), 50)} |')
tg = [r['tgt']['W5'] for r in syT if 'tgt' in r]
L += ['', f'own < 2 px: {sum(t["own"] < 2 for t in tg)}/{len(tg)}; < 5 px: {sum(t["own"] < 5 for t in tg)}; hidden (vis < .3 or < 40 px): '
      f'{sum(t["vis"] < 0.3 or t["npxmin"] < 40 for t in tg)}; border: {sum(t["border"] for t in tg)}; |cos| own vs epipolar > 0.9: '
      f'{sum((t["cosep"] or 0) > 0.9 for t in tg)}', '']
# verdict rates
L += ['## verdicts (synT ok / still; synS move / still)', '', '| set | pose | COMB ok/move | still | ORA (truth-mask region) ok | ORU (+untextured) ok |', '|---|---|---|---|---|---|']
for name, R in (('synT', syT), ('synS', syS)):
    for pose, RR in (('sensor', R), ('truth', [TR[(r['tag'], r['ci'])] for r in R])):
        rr = [r for r in RR if 'res' in r]; n = len(R)
        L.append(f'| {name} | {pose} | {sum(ok(r) for r in rr)} ({100 * sum(ok(r) for r in rr) / n:.0f} %) | {sum(r["res"]["W5"]["comb"] == "rej" for r in rr)} | '
                 f'{sum(r["res"]["W5"]["ora"]["v"] == "ok" for r in rr)} | {sum(r["res"]["W5"]["oru"]["v"] == "ok" for r in rr)} |')
# classes
L += ['', '## failed synT windows by class (0.5 s)', '']
rows = []
for pose, RR in (('sensor', syT), ('truth', [TR[(r['tag'], r['ci'])] for r in syT])):
    fails = [r for r in RR if not ok(r)]
    cc = collections.Counter(cls_T(r) for r in fails); top = collections.Counter(k[0] for k in cc.elements())
    L.append(f'**{pose} pose**: {len(fails)} failed of {len(RR)} -> ' + ', '.join(f'{k} {v}' for k, v in sorted(top.items())))
    L += [''] + [f'- {k[0]} {k[1]}: {v}' for k, v in sorted(cc.items())] + ['']
    ca = [r['cam']['W5'] for r in fails if cls_T(r)[0] == 'a']
    if ca: L += [f'  class a camera: translation median {pct([c["dC"] for c in ca], 50)} mm (p90 {pct([c["dC"] for c in ca], 90)}), head frozen {pct([c["dCf"] for c in ca], 50)} mm; '
                 f'rotation median {pct([c["dR"] for c in ca], 50)} deg (p90 {pct([c["dR"] for c in ca], 90)}), head range {pct([c["head"] for c in ca], 50)} deg; '
                 f'|cos| own vs epipolar > .9: {sum((r["tgt"]["W5"]["cosep"] or 0) > 0.9 for r in fails if cls_T(r)[0] == "a")}/{len(ca)}', '']
    if pose == 'sensor':
        for r in RR:
            c = r.get('cam', {}).get('W5', {}); t = r.get('tgt', {}).get('W5', {}); s = r.get('res', {}).get('W5', {})
            rows.append([r['tag'][-4:], r['ci'], 'synT', s.get('comb'), TR[(r['tag'], r['ci'])].get('res', {}).get('W5', {}).get('comb'),
                         '/'.join(cls_T(r)) if not ok(r) else '', c.get('dC'), c.get('dCf'), c.get('dR'), c.get('head'), c.get('nallow'), c.get('nf'),
                         t.get('own'), t.get('zoom'), t.get('par'), t.get('cosep'), t.get('vis'), t.get('depth'),
                         s.get('own', {}).get('At'), s.get('own', {}).get('thr'), s.get('own', {}).get('se'), s.get('own', {}).get('rho'), s.get('own', {}).get('why'),
                         s.get('ora', {}).get('v'), s.get('ora', {}).get('At'), np.mean([x['ov'] for x in r.get('fl', []) if x['t'] <= 0.5]) if r.get('fl') else None])
# still points judged 'move'
L += ['## still points judged move (0.5 s, COMB)', '']
for pose, RR in (('sensor', syS), ('truth', [TR[(r['tag'], r['ci'])] for r in syS])):
    mv = [r for r in RR if ok(r)]; cc = collections.Counter()
    for r in mv:
        t = r['tgt']['W5']; c = r['cam']['W5']; s = r['res']['W5']
        path = 'own' if s['own']['v'] == 'ok' else 'tile'
        if t.get('depth') is None: k = ('d', 'no depth')
        elif (t['par'] or 0) >= 1.0: k = ('a', 'real parallax >= 1 px')
        elif (t['fake'] or 0) >= 1.0 and pose == 'sensor': k = ('a', 'sensor transl. error parallax >= 1 px')
        else: k = ('c', f'measurement ({path})')
        cc[k] += 1
        if pose == 'sensor':
            rows.append([r['tag'][-4:], r['ci'], 'synS', s['comb'], '', '/'.join(k), c['dC'], c['dCf'], c['dR'], c['head'], c['nallow'], c['nf'],
                         None, None, t.get('par'), t.get('fake'), None, t.get('depth'), s['own'].get('At'), s['own'].get('thr'), s['own'].get('se'),
                         s['own'].get('rho'), path, None, None, None])
    L.append(f'**{pose}**: {len(mv)}/{len(RR)} move: ' + ', '.join(f'{k[0]} {k[1]} {v}' for k, v in sorted(cc.items())))
ps = [r['tgt']['W5'] for r in syS if 'tgt' in r and r['tgt']['W5'].get('depth')]
L += ['', f'still points expected camera parallax 0.5 s: median {pct([p["par"] for p in ps], 50)} px, p90 {pct([p["par"] for p in ps], 90)}; '
      f'total shift incl. rotation median {pct([p["tot"] for p in ps], 50)}, p90 {pct([p["tot"] for p in ps], 90)}; sensor-error parallax median '
      f'{pct([p["fake"] for p in ps], 50)}, p90 {pct([p["fake"] for p in ps], 90)}', '']
# camera still vs not: ok rate
cs = [r for r in syT if 'cam' in r]
for lab, sel in (('camera still', [r for r in cs if still(r['cam']['W5'])]), ('camera moving', [r for r in cs if not still(r['cam']['W5'])])):
    L.append(f'synT {lab}: {len(sel)} windows, ok {sum(ok(r) for r in sel)} ({100 * sum(ok(r) for r in sel) / max(len(sel), 1):.0f} %), '
             f'ORA ok {sum(r["res"]["W5"]["ora"]["v"] == "ok" for r in sel)}')
if AA:
    for name, R in (('synT', syT), ('synS', syS)):
        aa = [AA[(r['tag'], r['ci'])] for r in R]
        L.append(f'variant ALLOWALL (turning frames kept, sensor rotation pre-warp) {name}: ok/move {sum(ok(r) for r in aa)} / {len(aa)}, still {sum(r.get("res", {}).get("W5", {}).get("comb") == "rej" for r in aa)}; '
                 f'base-failed class a recovered: {sum(ok(AA[(r["tag"], r["ci"])]) for r in R if not ok(r) and name == "synT" and cls_T(r)[0] == "a")}')
hdr = ['seed', 'ci', 'kind', 'comb', 'comb_tru', 'class', 'dC_mm', 'dCheadfrozen_mm', 'dR_deg', 'head_deg', 'nallow', 'nf', 'own_px', 'zoom_px',
       'par_px', 'cosep|fake', 'vis', 'depth', 'At', 'thr', 'se', 'rho', 'why|path', 'ora', 'ora_At', 'ov']
with open(f'{N}/res/win46.tsv', 'w') as fo:
    fo.write('\t'.join(hdr) + '\n')
    for r in rows: fo.write('\t'.join('' if x is None else (f'{x:.2f}' if isinstance(x, float) else str(x)) for x in r) + '\n')
open(f'{N}/res/diag46.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))

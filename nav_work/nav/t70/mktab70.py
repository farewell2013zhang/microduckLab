"""t69/mktab68.py [VARIANTS]: T69 final (= t67/mktab67.py + re-acquisitions right / wrong; default T69a T69b T69). T67 final (untuned) main table = t66/mktab66c.py layout (cells false / major / minor / osh (mir) + refl59 /
segments, hit) for NEW, T61e, T66c and the T67 variants (default T67); pooled totals with major spill rate; frames hit new / lost vs T69
(twin + sim from the FRJ dumps, yard from the score67 per-frame dump; T66c yard = t66 final output rescored with score67); yard hit
frames, bird y61c 170-206 visible-moving frames hit, wrong held regions (heldchk64). -> res/t67_main_table.md"""
import json, collections, sys, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; R7 = f'{N}/t70/res'
VV = sys.argv[1:] or ['T69a', 'T69b', 'T69']
SRC = {'NEW': None, 'T61e_C12_S3+S4': f'{N}/t61e/res/sets', 'T66c_C12_S3+S4': f'{N}/t66/res/sets'}
for v in VV:
    if f'{v}_C12_S3+S4' not in SRC: SRC[f'{v}_C12_S3+S4'] = f'{N}/t69/res/sets' if v == 'T69' else f'{R7}/sets'
V = list(SRC)
SETS = [('twin s282+s283 (unseen)', 'fresh59_cd'), ('sim seq', 'sim_seq'), ('sim held', 'sim_held'), ('sim real (nodev)', 'sim_realnodev'),
        ('sim photo_old', 'sim_photo_old'), ('sim photo_gen', 'sim_photo_gen')]
def ld(p):
    try: return json.load(open(p))
    except Exception: return None
def frj(k, v):
    d = ld(f'{SRC[v]}/frj_{k}_{v}.json')
    return {(di, t, f): (h, sp) for di, t, f, h, mv, sp, fl, osh in d['rows']} if d else None
def cell(d, hit): return f"{d['false']}/{d['spill_major']}/{d['spill_minor']}/{d['osh']}({d.get('mir', 0)})+{d['refl']}/{d['seg_found']} of {d['seg']}, hit {hit}"
CS = ('false', 'spill_major', 'spill_minor', 'osh', 'mir', 'refl', 'seg_found', 'seg')
pool = {v: collections.Counter() for v in V}; rows = ['| set | ' + ' | '.join(V) + ' |', '|' + '---|' * (1 + len(V))]
HF = collections.defaultdict(set)
for nm, k in SETS:
    r = [nm]
    for v in V[1:]:
        d = ld(f'{SRC[v]}/dsc_{k}_{v}.json'); Rr = frj(k, v)
        if d is None: r.append('-'); continue
        h1 = sum(x[0] for (di, t, f), x in Rr.items() if di == 1) if Rr else d['newc']['hit']
        if v == V[1]:
            h0 = sum(x[0] for (di, t, f), x in Rr.items() if di == 0) if Rr else d['refc']['hit']
            r.insert(1, cell(d['refc'], h0))
            for c in CS: pool['NEW'][c] += d['refc'].get(c, 0)
            pool['NEW']['hit'] += h0
        r.append(cell(d['newc'], h1))
        for c in CS: pool[v][c] += d['newc'].get(c, 0)
        pool[v]['hit'] += h1
        if Rr: HF[v] |= {(nm, t, f) for (di, t, f), x in Rr.items() if di == 1 and x[0]}
    rows.append('| ' + ' | '.join(r) + ' |')
def yjs(v):
    if v == 'NEW': return None
    if v == 'T66c_C12_S3+S4': return ld(f'{N}/t67/res/sets/score61_yard61_T66c_rescore.json')
    return ld(f'{SRC[v]}/score61_yard61_{v}.json')
r = ['yard y61 (visits of 16)']; YH = {}
for v in V:
    d = yjs(v)
    if not d: r.append('-'); continue
    r.append(f"{d['false_frames']}/{d['spill_major']}/{d['spill_minor']}/{d['osh_frames']}+{d['refl_frames']}/{d['seg_found']} of {d['seg']}, hit {d['vm_hit']}, visits {d['visits_found']}")
    for c, c2 in (('false', 'false_frames'), ('spill_major', 'spill_major'), ('spill_minor', 'spill_minor'), ('osh', 'osh_frames'), ('seg_found', 'seg_found'), ('seg', 'seg'), ('hit', 'vm_hit'), ('visits', 'visits_found')):
        pool[v][c] += d[c2]
    if 'vmh' in d: YH[v] = {(t, k, f) for t, k, f, h in d['vmh'] if h}; YH[v + '_all'] = d['vmh']
rows.append('| ' + ' | '.join(r) + ' |')
out = ['# T70 final (untuned) main table (reference T69)', '', 'Cells: false / major spill / minor spill / own shadow-reflection osh (mirror mir) + refl59 frames / segments found of N, hit frames',
       '(twin + sim hit frames from the FRJ dumps; yard hit = visible-moving animal frames hit).', ''] + rows
out += ['', '## Pooled (twin s282+s283 + sim 5 domains + yard y61)', '',
        '| variant | false | major spill | minor spill | own shadow/refl osh (mir) + refl59 | segments of 233 | yard visits of 16 | hit frames | major spill rate (major / hit, twin+sim) |', '|' + '---|' * 9]
for v in V:
    yd = yjs(v); yh = yd['vm_hit'] if yd else 0; p = pool[v]; ts = p['hit'] - yh
    out.append(f"| {v} | {p['false']} | {p['spill_major']} | {p['spill_minor']} | {p['osh']} ({p['mir']}) + {p['refl']} | {p['seg_found']} of {p['seg']} | {p['visits']} | {p['hit']} (twin+sim {ts}, yard {yh}) | {p['spill_major']}/{ts} = {100 * p['spill_major'] / max(ts, 1):.1f} % |")
ref = 'T69_C12_S3+S4'
def rdir(v): return N + '/t69/res' if v == ref else (N + '/t66/res' if v in ('T66c_C12_S3+S4', 'T61e_C12_S3+S4') else R7)
out += ['', '## T69 extras vs T69', '', '| variant | yard hit frames | bird y61c 170-206 vm frames hit | twin+sim hits new / lost vs T69 | yard hits new / lost vs T69 | wrong held regions sim / twin / yard | re-acquisitions right / wrong / other / dropped (twin+sim+yard) | re-acquired-chain regions on / wrong |', '|---|---|---|---|---|---|---|---|']
LOST = {}
for v in V[2:]:
    if v == ref: continue
    yd = yjs(v); bird = '-'
    if v + '_all' in YH:
        b = [(f, h) for t, k, f, h in YH[v + '_all'] if t == 'y61c_l_s603' and k == 0 and 170 <= f <= 206]; bird = f"{sum(h for _, h in b)} of {len(b)}"
    a, bb = HF.get(ref, set()), HF.get(v, set()); ya, yb = YH.get(ref, set()), YH.get(v, set())
    wh = []
    for s_ in ('sim', 'twin', 'yard'):
        q = ld(f"{rdir(v)}/hc_final_{v.split('_')[0]}_{s_}.json"); wh.append(str(q['wrong']) if q else '-')
    rq = collections.Counter()
    for s_ in ('twin', 'sim', 'yard'):
        q = ld(f"{rdir(v)}/rq_final_{v.split('_')[0]}_{s_}.json")
        if q: rq.update({k: q[k] for k in ('right', 'wrong', 'other', 'dropped', 'on', 'rwrong')})
    out.append(f"| {v} | {yd['vm_hit'] if yd else '-'} | {bird} | +{len(bb - a)} / -{len(a - bb)} | +{len(yb - ya)} / -{len(ya - yb)} | {' / '.join(wh)} | {rq['right']} / {rq['wrong']} / {rq['other']} / {rq['dropped']} | {rq['on']} / {rq['rwrong']} |")
    LOST[v] = dict(twin_sim=sorted(a - bb), yard=sorted(ya - yb), new_yard=sorted(yb - ya))
json.dump(LOST, open(f'{R7}/lost_vs_T69.json', 'w'), default=list)
FA = collections.Counter()
for v in V[2:]:
    vn = v.split('_')[0]; fa = [0, 0]
    for k in ('fresh59_cd', 'sim_seq', 'sim_held', 'sim_realnodev', 'sim_photo_old', 'sim_photo_gen'):
        d = ld(f'{R7}/fa/dsc_{k}_{vn}.json')
        if d: fa[0] += len({tuple(x) for x in d['falsef']}); fa[1] += 1
    d = ld(f'{R7}/sets/score61_yard61_FA_{vn}.json')
    if d: fa[0] += len({(t, f) for t, f, i, w in d['fids']}); fa[1] += 1
    FA[v] = fa[0] if fa[1] == 7 else None
out += ['', '## false_all (false frames over ALL chunk frames, same rule; res/fa)', '', '| variant | false_all |', '|---|---|'] + [f'| {v} | {FA[v]} |' for v in V[2:]]
PF = ld(f'{R7}/fa/pooled.json') or {}
out += ['', '## Pooled false columns, old and exclusive (all sets: twin s282+s283 + sim 5 domains + yard y61; from res/fa, same scorer rules)', '',
        'OLD: false = false frames inside the case windows (= the pooled false column above); false_all = same rule over ALL chunk frames.',
        'EXCLUSIVE (user rule 2026-12-26): false2 = only false regions farther than max(16, 0.5 x truth bbox) half px from the truth; a nearer one',
        'counts as spill2 (spill2 = spill blob or near-truth false region). win = inside the case windows, _all = all chunk frames.', '',
        '| variant | false (old, win) | false_all (old) | false2 (excl, win) | false2_all (excl) | spill2 (excl, win) | spill2_all (excl) |', '|---|---|---|---|---|---|---|']
out += [f"| {v} | {q['false']} | {q['false_all']} | {q['false2']} | {q['false2_all']} | {q['spill2']} | {q['spill2_all']} |" for v, q in PF.items()]
txt = '\n'.join(out) + '\n'; open(f'{R7}/t70_main_table.md', 'w').write(txt); print(txt)

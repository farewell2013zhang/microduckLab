"""t71/mktab71.py: T71 final (untuned) main table vs T70 (from t70/mktab70.py). Windowed cells from res/sets (T71) and t70/res/sets (T70);
false_all / false2 / spill2 from res/fa/pooled.json; per-frame ALLF dumps res/allf/frj_<set>_<V>.json (twin + sim) and the yard FA score
for miss, changed frames and the 4 target clips. -> res/t71_main_table.md, res/changed71.json, res/changed71_list.txt (draw71 input)."""
import json, collections, os, sys
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; R = f'{N}/t71/res'
VV = sys.argv[1:] or ['T70', 'T71']; SRC = {v: (f'{N}/t70/res' if v == 'T70' else R) for v in VV}; CAND = VV[-1]
SETS = [('twin s282+s283', 'fresh59_cd', 'fresh59'), ('sim seq', 'sim_seq', 'sim'), ('sim held', 'sim_held', 'sim'), ('sim real (nodev)', 'sim_realnodev', 'sim'),
        ('sim photo_old', 'sim_photo_old', 'sim'), ('sim photo_gen', 'sim_photo_gen', 'sim')]
def ld(p):
    try: return json.load(open(p))
    except Exception: return None
CS = ('false', 'spill_major', 'spill_minor', 'osh', 'refl', 'seg_found', 'seg', 'hit', 'miss', 'mov')
pool = {v: collections.Counter() for v in VV}; rows = ['| set | ' + ' | '.join(VV) + ' |', '|' + '---|' * (1 + len(VV))]; HF = {v: set() for v in VV}
for nm, k, st in SETS:
    r = [nm]
    for v in VV:
        d = ld(f'{SRC[v]}/sets/dsc_{k}_{v}_C12_S3+S4.json'); fr = ld(f'{SRC[v]}/sets/frj_{k}_{v}_C12_S3+S4.json')
        c = d['newc']; h = sum(x[3] for x in fr['rows'] if x[0] == 1); mv = h + sum(1 for x in fr['rows'] if x[0] == 1 and x[4] and not x[3])
        HF[v] |= {(st, x[1], x[2]) for x in fr['rows'] if x[0] == 1 and x[3]}
        r.append(f"{c['false']}/{c['spill_major']}/{c['spill_minor']}/{c['osh']}+{c['refl']}/{c['seg_found']} of {c['seg']}, hit {h}, miss {mv - h}")
        for q in CS[:7]: pool[v][q] += c.get(q, 0)
        pool[v]['hit'] += h; pool[v]['miss'] += mv - h; pool[v]['ts_hit'] += h
    rows.append('| ' + ' | '.join(r) + ' |')
def yjs(v): return ld(f'{SRC[v]}/sets/score61_yard61_{v}_C12_S3+S4.json')
r = ['yard y61']; YH = {}
for v in VV:
    d = yjs(v); r.append(f"{d['false_frames']}/{d['spill_major']}/{d['spill_minor']}/{d['osh_frames']}+{d['refl_frames']}/{d['seg_found']} of {d['seg']}, hit {d['vm_hit']}, miss {d['vm_frames'] - d['vm_hit']}, visits {d['visits_found']}")
    for c, c2 in (('false', 'false_frames'), ('spill_major', 'spill_major'), ('spill_minor', 'spill_minor'), ('osh', 'osh_frames'), ('seg_found', 'seg_found'), ('seg', 'seg'), ('hit', 'vm_hit')):
        pool[v][c] += d[c2]
    pool[v]['miss'] += d['vm_frames'] - d['vm_hit']; YH[v] = {('yard61', t, f) for t, k, f, h in d['vmh'] if h}; YH[v + '_all'] = d['vmh']
rows.append('| ' + ' | '.join(r) + ' |')
PF = ld(f'{R}/fa/pooled.json') or {}
def rt(v):
    t = open(f'{SRC[v]}/runtime_{v}.txt').readline(); ms = float(t.split('=')[1].split('ms')[0])
    if v != 'T70':
        tt = n = 0
        for root, _, fs in os.walk(f'{N}/t71/out/det71' + ('' if v == 'T71' else 'b')):
            for fn in fs:
                if fn.startswith('time71_'): a, b = open(f'{root}/{fn}').read().split()[:2]; tt += float(a); n += int(b)
        return ms, 1000 * tt / max(n, 1)
    return ms, 0.0
out = [f'# T71 final (untuned) main table: {", ".join(VV)} (candidate {CAND} vs T70)', '',
       'Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.', '',
       '## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)', '',
       '| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |', '|---|---|---|---|---|---|---|---|']
for v in VV:
    q = PF.get(v, {}); p = pool[v]
    out.append(f"| {v} | {q.get('false2')} | {q.get('false2_all')} | {q.get('spill2')} | {q.get('spill2_all')} | {p['miss']} | {q.get('false')} | {q.get('false_all')} |")
out += ['', 'Exclusive false_all = false2_all.', '', '## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss', ''] + rows
out += ['', '## Pooled (windowed)', '', '| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T70 (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (hold + oos71) |', '|' + '---|' * 13]
for v in VV:
    p = pool[v]; yd = yjs(v); ts = p['ts_hit']; yh = yd['vm_hit']
    b = [(f, h) for t, k, f, h in YH[v + '_all'] if t == 'y61c_l_s603' and k == 0 and 170 <= f <= 206]
    wh = [str((ld(f"{SRC[v]}/hc_final_{v}_{s}.json") or {}).get('wrong', '-')) for s in ('sim', 'twin', 'yard')]
    rq = collections.Counter()
    for s in ('twin', 'sim', 'yard'):
        q = ld(f"{SRC[v]}/rq_final_{v}_{s}.json")
        if q: rq.update({k: q[k] for k in ('right', 'wrong', 'on', 'rwrong')})
    ms, mo = rt(v)
    nl = f"+{len(HF[v] - HF['T70'])} / -{len(HF['T70'] - HF[v])}; +{len(YH[v] - YH['T70'])} / -{len(YH['T70'] - YH[v])}"
    out.append(f"| {v} | {p['false']} | {p['spill_major']} | {p['spill_minor']} | {ts} / {yh} | {p['miss']} | {100 * p['spill_major'] / max(ts, 1):.2f} % | {100 * p['spill_minor'] / max(ts, 1):.2f} % | {nl} | {sum(h for _, h in b)} of {len(b)} | {' / '.join(wh)} | {rq['right']} / {rq['wrong']} ({rq['on']} / {rq['rwrong']}) | {ms + mo:.2f} ({ms:.2f} + {mo:.2f}) |")
LOST = dict(twin_sim_lost=sorted(HF['T70'] - HF[CAND]), twin_sim_new=sorted(HF[CAND] - HF['T70']), yard_lost=sorted(YH['T70'] - YH[CAND]), yard_new=sorted(YH[CAND] - YH['T70']))
# ---- per-frame ALLF states and changed frames
def states(v):
    S = collections.defaultdict(set)   # (st, tag, f) -> set of error kinds
    for nm, k, st in SETS:
        fr = ld(f'{R}/allf/frj_{k}_{v}.json'); fa = ld(f'{R}/fa/dsc_{k}_{v}.json')
        for di, t, f, h, mv, sp, fl, osh in (fr['rows'] if fr else []):
            if di != 1: continue
            S[(st, t, f)]
            if fl: S[(st, t, f)].add('false')
            if sp == 'major': S[(st, t, f)].add('major')
            if mv and not h: S[(st, t, f)].add('miss')
            if mv and h: S[(st, t, f)].add('hit')
        for t, f in (fa or {}).get('false2f', []): S[(st, t, f)].add('false2')
        for t, f in (fa or {}).get('spill2f', []): S[(st, t, f)].add('spill2')
    d = ld(f'{R}/sets/score61_yard61_FA_{v}.json')
    for t, k, f, h in d['vmh']: S[('yard61', t, f)].add('hit' if h else 'miss')
    for t, f, i, w in d['fids']: S[('yard61', t, f)].add('false')
    for t, f, w in d.get('false2f', []): S[('yard61', t, f)].add('false2')
    for t, f, w in d.get('spill2f', []): S[('yard61', t, f)].add('spill2')
    return S
SS = {v: states(v) for v in VV}; SA, SB = SS['T70'], SS[CAND]; CH = []
for key in sorted(set(SA) | set(SB)):
    a, b = SA.get(key, set()), SB.get(key, set())
    ea, eb = a & {'false', 'false2', 'major', 'miss', 'spill2'}, b & {'false', 'false2', 'major', 'miss', 'spill2'}
    if ea != eb: CH.append((key, sorted(a), sorted(b)))
cnt = collections.Counter()
for key, a, b in CH:
    for e in ('false', 'false2', 'spill2', 'major', 'miss'):
        if e in a and e not in b: cnt[e + ' fixed'] += 1
        if e in b and e not in a: cnt[e + ' new'] += 1
out += ['', f'## Changed frames T70 -> {CAND} over ALL chunk frames (per frame error kinds; a frame can have several)', '', f'| kind | fixed (T70 had, {CAND} not) | new ({CAND} has, T70 not) |', '|---|---|---|']
out += [f"| {e} | {cnt[e + ' fixed']} | {cnt[e + ' new']} |" for e in ('false', 'false2', 'spill2', 'major', 'miss')]
TG = [('twin s282 3520-3536', 'fresh59', 't59c_l_s282', 3520, 3536), ('twin s283 4849-4856', 'fresh59', 't59d_l_s283', 4849, 4856),
      ('sim s320 5-9', 'sim', 'vs59rea_boxes_tile_cardboard_s320', 5, 9), ('sim s303 162-163', 'sim', 'vs59hld_cylinder_tile_pulsing_s303', 162, 163)]
out += ['', '## The 4 target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit', '', '| clip | frames | ' + ' | '.join(VV) + ' |', '|' + '---|' * (2 + len(VV))]
for nm, st, t, f0, f1 in TG:
    r = [nm, str(f1 - f0 + 1)]
    for S in (SS[v] for v in VV):
        c = collections.Counter(e for f in range(f0, f1 + 1) for e in S.get((st, t, f), ()))
        r.append(' / '.join(str(c[e]) for e in ('false', 'false2', 'spill2', 'major', 'miss', 'hit')))
    out.append('| ' + ' | '.join(r) + ' |')
txt = '\n'.join(out) + '\n'; open(f'{R}/t71_main_table.md', 'w').write(txt); print(txt)
json.dump(dict(lost=LOST, changed=CH), open(f'{R}/changed71.json', 'w'), default=list)
with open(f'{R}/changed71_list.txt', 'w') as fh:
    for (st, t, f), a, b in CH: fh.write(f"{st} {t} {f} T70:{'+'.join(a) or 'ok'} T71:{'+'.join(b) or 'ok'}\n")

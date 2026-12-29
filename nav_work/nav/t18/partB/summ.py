"""T18 partB summ.py: tables from ana_TAG.npz (t9b_l_s37/39/42 pooled). Prints markdown; writes summary.json."""
import numpy as np, json, sys
TAGS = ['t9b_l_s37', 't9b_l_s39', 't9b_l_s42']
TE = 4.0
KEYS = ['rec', 'tru', 'trR', 'trT', 'sf', 'real', 'O_rec', 'O_tru', 'O_sf', 'O_real', 'O_tru_noocc']
Z = [np.load(f'ana_{t}.npz') for t in TAGS]
cat = lambda p: np.concatenate([z[p] for z in Z])
# frame table broadcast to pixels / blobs
foff = np.cumsum([0] + [len(z['ft_i']) for z in Z[:-1]])
pfi = np.concatenate([z['px_fi'] + o for z, o in zip(Z, foff)]); bfi = np.concatenate([z['bl_fi'] + o for z, o in zip(Z, foff)])
ft = {k: cat(f'ft_{k}') for k in ('rot', 'tn', 'terr', 'rerr', 'rerr_sf', 'tdir', 'hl', 'speed')}
P = {k: cat(f'px_{k}').astype(np.float32) for k in KEYS + ['h', 'Z', 'ft']}
lab = cat('px_lab').astype(np.int8)
# T18 label fix: the T7v truth misses the mover at close range / in shade -> pixels inside the projected box (+8 net px) and every
# pixel of frames where the box is not projected but the mover is < 1.2 m are 'unknown' (3), not static
dist = cat('ft_dist'); box = cat('ft_box') / 4.0
unk_f = ~np.isfinite(box).all(1) & (dist < 1.2)
gx = np.tile(np.arange(1, 90, 3), len(range(1, 160, 3))); gy = np.repeat(np.arange(1, 160, 3), len(range(1, 90, 3)))
npf = len(gx); pc = np.concatenate([np.tile(gx, len(z['ft_i'])) for z in Z]); pr = np.concatenate([np.tile(gy, len(z['ft_i'])) for z in Z])
bx = box[pfi]
inb = np.isfinite(bx).all(1) & (pc >= bx[:, 0] - 8) & (pc <= bx[:, 2] + 8) & (pr >= bx[:, 1] - 8) & (pr <= bx[:, 3] + 8)
lab[(lab == 0) & (inb | unk_f[pfi])] = 3
print('unknown px (mover box / close mover w/o projection):', int((lab == 3).sum()), 'frames close w/o box', int(unk_f.sum()))
ref = cat('px_ref').astype(np.float32)
edge = cat('px_edge'); cls = cat('px_cls')
OUT = {}
print('## frames', len(ft['rot']), 'static px', int((lab == 0).sum()), 'mover px', int((lab == 1).sum()))
print('step error (logged vs truth FK), per net frame: rot err deg p50/p90/p99', np.nanpercentile(ft['rerr'], [50, 90, 99]).round(2),
      'after stepfix', np.nanpercentile(ft['rerr_sf'], [50, 90, 99]).round(2), '| transl err mm p50/p90', (np.nanpercentile(ft['terr'], [50, 90]) * 1e3).round(1),
      '| truth transl mm p50/p90', (np.nanpercentile(ft['tn'], [50, 90]) * 1e3).round(1), '| dir err deg p50/p90', np.nanpercentile(ft['tdir'], [50, 90]).round(0))
SK = ['rec', 'tru', 'trR', 'trT', 'sf', 'real', 'O_rec', 'O_tru', 'O_real']


def table(name, edges, val, mask=None, fmt='{:.2g}'):
    print(f'\n### static pixels by {name}: % with score >= {TE} (mean)')
    print('| bin | n | ' + ' | '.join(SK) + ' |'); print('|' + '---|' * (len(SK) + 2))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lab == 0) & (val >= a) & (val < b)
        if mask is not None: m &= mask
        if m.sum() < 200: continue
        r = [100 * float((P[k][m] >= TE).mean()) for k in SK]; mu = [float(P[k][m].mean()) for k in SK]
        rows.append(dict(bin=[a, b], n=int(m.sum()), pct=r, mean=mu))
        print(f'| {fmt.format(a)}-{fmt.format(b)} | {int(m.sum())} | ' + ' | '.join(f'{x:.2f} ({y:.2f})' for x, y in zip(r, mu)) + ' |')
    OUT[name] = rows


m = lab == 0
print('\n### all static pixels: % >= TE (mean) | mover pixels % >= TE')
for k in KEYS:
    print(f'- {k}: static {100 * (P[k][m] >= TE).mean():.2f}% ({P[k][m].mean():.3f}) | mover {100 * (P[k][lab == 1] >= TE).mean():.1f}% | band {100 * (P[k][lab == 2] >= TE).mean():.1f}%')
table('height_m', [-1, 0.02, 0.1, 0.3, 0.6, 1.2, 5], P['h'])
table('depth_m', [0, 0.5, 1, 2, 4, 60], P['Z'])
table('transl_mm_per_frame', [0, 2, 5, 10, 20, 100], ft['tn'][pfi] * 1e3)
table('rot_deg_per_frame', [0, 0.5, 2, 5, 10, 90], ft['rot'][pfi])
table('rot_err_deg', [0, 0.2, 0.5, 1, 2, 90], ft['rerr'][pfi])
table('depth_edge', [0, 0.5, 2], edge.astype(np.float32))
table('class_floor0_wall1_other2', [0, 1, 2, 3, 4], cls.astype(np.float32))
table('floor_reflectance(floor px)', [0, 0.015, 0.045, 0.2], ref, mask=(cls == 0) & (ft['rot'][pfi] >= 2))
table('height_m_no_edge', [-1, 0.02, 0.1, 0.3, 0.6, 1.2, 5], P['h'], mask=~edge)
# parallax model: translation flow of the point ~ |t| / Z (px): is static firing explained by it?
table('transl_flow_px(|t|/Z*f)', [0, 0.2, 0.5, 1, 2, 4, 100], P['ft'])
table('transl_flow_err_px(|t_err|/Z*f)', [0, 0.1, 0.3, 1, 3, 100], ft['terr'][pfi] / np.maximum(P['Z'], 0.05) * 108.65)

# blobs
B = {k: cat(f'bl_{k}') for k in KEYS + ['lab', 'area', 'h', 'Z', 'edge', 'cls', 'hmax', 'cache']}


def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


bb = cat('bl_bb').astype(float); bxb = box[bfi]
ovb = np.isfinite(bxb).all(1) & (bb[:, 2] >= bxb[:, 0] - 8) & (bb[:, 0] <= bxb[:, 2] + 8) & (bb[:, 3] >= bxb[:, 1] - 8) & (bb[:, 1] <= bxb[:, 3] + 8)
B['lab'] = np.where((B['lab'] == 0) & (ovb | unk_f[bfi]), -1, B['lab'])
mv, stt = B['lab'] == 1, B['lab'] == 0
print(f'\n### net blobs (cache mask, pre-gate, area >= 4 px at 90x160): mover {int(mv.sum())}, static {int(stt.sum())}')
print('| score | AUC mover vs static | mover recall @TE | static strong @TE | thr at rec-recall | static strong @ that thr |'); print('|---|---|---|---|---|---|')
rr = float((B['rec'][mv] >= TE).mean()); BLR = {}
for k in KEYS:
    thr = float(np.quantile(B[k][mv], 1 - rr))
    BLR[k] = dict(auc=auc(B[k][mv], B[k][stt]), rec=float((B[k][mv] >= TE).mean()), fp=float((B[k][stt] >= TE).mean()), thr=thr, fp_eq=float((B[k][stt] >= thr).mean()))
    print(f"| {k} | {BLR[k]['auc']:.3f} | {100 * BLR[k]['rec']:.1f}% | {100 * BLR[k]['fp']:.1f}% | {thr:.2f} | {100 * BLR[k]['fp_eq']:.1f}% |")
OUT['blobs'] = BLR
s4 = stt & (B['rec'] >= TE)
print(f'\n### static blobs strong under rec (n={int(s4.sum())}): what are they')
for nm, v, ed in [('median height m', B['h'], [-1, 0.02, 0.1, 0.3, 0.6, 5]), ('median depth m', B['Z'], [0, 0.5, 1, 2, 60]), ('depth-edge frac', B['edge'], [0, 0.2, 0.5, 1.01])]:
    h1 = np.histogram(v[s4], ed)[0]; h0 = np.histogram(v[stt], ed)[0]
    print(f'- {nm} bins {ed}: strong {h1.tolist()} / all static {h0.tolist()}')
for k in ['tru', 'trR', 'trT', 'sf', 'real', 'O_rec', 'O_tru', 'O_real']:
    print(f'- of these, still strong under {k}: {100 * (B[k][s4] >= TE).mean():.0f}%  (under {k} at equal-recall thr: {100 * (B[k][s4] >= BLR[k]["thr"]).mean():.0f}%)')
bf = bfi
for nm, v, ed in [('rot err deg', ft['rerr'][bf], [0, 0.2, 0.5, 1, 90]), ('rot deg/frame', ft['rot'][bf], [0, 0.5, 2, 5, 90]), ('transl mm/frame', ft['tn'][bf] * 1e3, [0, 2, 5, 10, 100])]:
    h1 = np.histogram(v[s4], ed)[0]; h0 = np.histogram(v[stt], ed)[0]
    print(f'- {nm} bins {ed}: strong {h1.tolist()} / all static {h0.tolist()}  -> rate {np.round(100 * h1 / np.maximum(h0, 1), 1).tolist()}%')
json.dump(OUT, open('summary.json', 'w'), indent=1)

"""t45b/births45b.py [SET ...]: design 055 T45b - birth case lists of the baseline tracker c3m3 (every lock accepted), for an offline
'stop and look' test applied per lock birth and a tracker-level estimate (t45b/tracker45b.py) in the T43 style.

SETS: twin_new / twin_old (t9n* / t9* 12 recordings each; rows t43b/out/TAG.trk_rp_lg.jsonl == c3c (= c3m3 twin), lock masks
t43b/out/TAG.emask_lg.npz, labels t28/sc/frames_TAG_rp_c3c_v38.npz (vis/on/trk), truth speed t19/truth/TAG.truth19.npz (fair36),
SENSOR pose t19/res/rs_TAG.npz Rr_cv / Cr (REALSTEP=real, as eval43b), frames t9/runs/TAG_frames/%06d.jpg, ToF t9/runs/TAG.jsonl 'tofz');
sim_photo / sim_simreal / sim_simrec / sim_style / sim_t13c / sim_long (vision-sim held-out, step S = sensor model; rows
t43b/out/KEY_S.trk_lg43b.jsonl == c3m3, masks KEY_S.emask_lg.npz, labels t31|t34/sc/KEY_S_c3m3.npz, truth t36/res/simtruth36.npz,
SENSOR step from the sequence npz (sim31 'S': evalset gyro_rel/joint_step, datagen rel/step) chained as t45/sim45.py).
Default: all sets.

Lock = maximal run of st=='track' frames with one lock id (rows field 'id' increments at every birth; one run per id, checked).
Per birth: label = majority over the lock's frames in the first 1 s (right = on, wrong = trk & ~on [& ~unk in sim]; 'unk' if none).
Camera (sensor pose): turn_1s_deg / move_1s_m = cumulative per-frame rotation angle / camera-centre path over [birth, birth + 1 s];
net_turn_1s_deg / net_move_1s_m = birth -> +1 s; same for 0.5 s; standing = move_05_m < 0.03 and turn_05_deg / 0.5 s < 20 deg/s
(cumulative, so head sway back and forth is not hidden).
Per-lock counts (whole lock life, for 'reject this birth' = drop these frames): n_trk (tracked, sim: ~unk), n_on (on target), n_aw
(wrong tracked), n_k3_on, n_fk_on, n_fk2_on (on target AND in the kept3 / fair-keep fk / fk2 denominators of fair36.masks).
Out t45b/out/births_SET.json (list of births) + t45b/out/recs_SET.json (per recording totals: k3, k3on, fk, fkon, fk2, fk2on, trk, aw).
Prints a summary per set only."""
import sys, os, json, glob, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t36', 't31', 't34'): sys.path.insert(0, f'{N}/{p}')
import fair36 as F36
import sim31, sim34  # noqa  (sim34 adds the 'long' domain to sim31)
OUT = f'{N}/t45b/out'
SIMDOMS = ('photo', 'simreal', 'simrec', 'style', 't13c', 'long')
ALLSETS = ['twin_new', 'twin_old'] + [f'sim_{d}' for d in SIMDOMS]


def ang(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def locks(rows):
    tr = np.array([r['st'] == 'track' for r in rows]); ids = np.array([r['id'] for r in rows]); out = []; i = 0; n = len(rows)
    while i < n:
        if tr[i]:
            j = i
            while j < n and tr[j] and ids[j] == ids[i]: j += 1
            out.append((i, j - 1, int(ids[i]))); i = j
        else: i += 1
    assert len({o[2] for o in out}) == len(out), 'lock id with more than one track run'
    return out


def cam_stats(R, C, t, i0):
    """R[i]: camera->world rotation (any consistent chain), C[i]: centre, t: times. Stats over (i0, t0+1 s] and (i0, t0+0.5 s]."""
    d = {}
    for nm, T in (('1s', 1.0), ('05', 0.5)):
        j = i0
        while j + 1 < len(t) and t[j + 1] - t[i0] <= T + 1e-6: j += 1
        if j == i0: d.update({f'turn_{nm}_deg': None, f'move_{nm}_m': None, f'net_turn_{nm}_deg': None, f'net_move_{nm}_m': None, f'dur_{nm}_s': 0.0}); continue
        d[f'turn_{nm}_deg'] = round(sum(ang(R[k], R[k + 1]) for k in range(i0, j)), 3)
        d[f'move_{nm}_m'] = round(float(sum(np.linalg.norm(C[k + 1] - C[k]) for k in range(i0, j))), 4)
        d[f'net_turn_{nm}_deg'] = round(ang(R[i0], R[j]), 3); d[f'net_move_{nm}_m'] = round(float(np.linalg.norm(C[j] - C[i0])), 4)
        d[f'dur_{nm}_s'] = round(float(t[j] - t[i0]), 3)
    dur = d['dur_05_s']
    d['standing'] = bool(dur >= 0.3 and d['move_05_m'] < 0.03 and d['turn_05_deg'] / max(dur, 1e-3) < 20.0)
    return d


def build(seq, rows, on, trk, vis, unk, k3, fk, fk2, R, C, t, fps, mask_path, extra):
    n = min(len(rows), len(on), len(R)); rows = rows[:n]
    on, trk, vis, unk, k3, fk, fk2 = (a[:n] for a in (on, trk, vis, unk, k3, fk, fk2))
    st = np.array([r['st'] == 'track' for r in rows]); agree = float((st == trk).mean())
    mi = {}
    if mask_path and os.path.exists(mask_path): mi = {int(v): k for k, v in enumerate(np.load(mask_path)['i'])}
    wrong = trk & ~on & ~unk; B = []
    for (b, e, lid) in locks(rows):
        s = np.arange(b, e + 1); first = s[t[s] - t[b] <= 1.0 + 1e-6]
        nr, nw = int(on[first].sum()), int(wrong[first].sum())
        lab = 'right' if nr > nw else ('wrong' if nw > nr else ('unk' if nr == nw == 0 else 'tie'))
        mk = mi.get(b); mf = b if mk is not None else next((int(x) for x in s if int(x) in mi), None)
        ent = dict(key=f'{seq}|{lid}', seq=seq, lock_id=lid, birth=int(b), end=int(e), t_birth=round(float(t[b]), 3), dur_s=round(float(t[e] - t[b]), 3),
                   label=lab, n1s_right=nr, n1s_wrong=nw, bb=rows[b].get('bb'), half=rows[b].get('half'), uv=[rows[b].get('u'), rows[b].get('v')],
                   mask_path=mask_path if mi else None, mask_idx=(mi.get(mf) if mf is not None else None), mask_frame=mf,
                   n_frames=int(len(s)), n_trk=int((trk[s] & ~unk[s]).sum()), n_on=int(on[s].sum()), n_aw=int(wrong[s].sum()),
                   n_k3_on=int((on & k3)[s].sum()), n_fk_on=int((on & fk)[s].sum()), n_fk2_on=int((on & fk2)[s].sum()))
        ent.update(cam_stats(R, C, t, b)); ent.update(extra(b)); B.append(ent)
    tot = dict(k3=int(k3.sum()), k3on=int((on & k3).sum()), fk=int(fk.sum()), fkon=int((on & fk).sum()), fk2=int(fk2.sum()), fk2on=int((on & fk2).sum()),
               trk=int((trk & ~unk).sum()), aw=int(wrong.sum()), n=int(n), fps=float(fps), st_agree=agree, n_births=len(B))
    return B, tot


def twin(SET):
    pre = 't9' if SET == 'twin_old' else 't9n'
    tags = [f'{pre}{a}_l_s{s}' for a in ('b', 'f1', 'f2', 'f12') for s in (37, 39, 42)]
    ALLB, RECS = [], {}
    for tag in tags:
        rf = f'{N}/t43b/out/{tag}.trk_rp_lg.jsonl'
        if not os.path.exists(rf): print('missing', rf); continue
        rows = [json.loads(l) for l in open(rf)]
        lb = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz'); on, trk, vis = (lb[k].astype(bool) for k in ('on', 'trk', 'vis'))
        n0 = len(vis); sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n0]
        k3, fk, fk2, _ = F36.masks(vis, sp)
        rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); R, C, t = rs['Rr_cv'], rs['Cr'], rs['sim_t']
        fdir = f'{N}/t9/runs/{tag}_frames'
        ex = lambda b, fdir=fdir: dict(frame=f'{fdir}/{b:06d}.jpg' if os.path.exists(f'{fdir}/{b:06d}.jpg') else None)
        B, tot = build(tag, rows, on, trk, vis, np.zeros(n0, bool), k3, fk, fk2, R, C, t, 15.0, f'{N}/t43b/out/{tag}.emask_lg.npz', ex)
        tot['frames_dir'] = fdir; tot['tof_rows'] = sum(1 for l in open(f'{N}/t9/runs/{tag}.jsonl') if '"tofz"' in l)
        ALLB += B; RECS[tag] = tot
    return ALLB, RECS


def sim_pose(q):
    p, kind = sim31._path(q); z = np.load(p); fps = sim31.fps_of(q)
    if kind == 'evalset':
        rel, stp = z['gyro_rel'], z['joint_step']; t = np.array([json.loads(l)['t'] for l in open(str(p)[:-4] + '.jsonl')], float)
    else:
        rel, stp = z['rel'], z['step']; t = np.arange(len(rel)) / fps
    n = len(rel); R = np.zeros((n, 3, 3)); C = np.zeros((n, 3)); Ri = np.eye(3); Ci = np.zeros(3)
    for i in range(n):
        if i > 0: Ri = Ri @ np.asarray(rel[i], float).T; Ci = Ci - Ri @ np.asarray(stp[i], float)
        R[i] = Ri; C[i] = Ci
    return R, C, t[:n], fps


def sim(dom):
    T = np.load(f'{N}/t36/res/simtruth36.npz'); ALLB, RECS = [], {}
    for q in sim31.seqs(dom):
        k = q.replace('/', '__'); rf = f'{N}/t43b/out/{k}_S.trk_lg43b.jsonl'
        lab = f'{N}/{"t34" if dom == "long" else "t31"}/sc/{k}_S_c3m3.npz'
        if not os.path.exists(rf) or not os.path.exists(lab): print('missing', k); continue
        rows = [json.loads(l) for l in open(rf)]
        lb = np.load(lab); on, trk, vis = (lb[x].astype(bool) for x in ('on', 'trk', 'vis'))
        unk = T[f'{k}|unk'].astype(bool); fps = float(T[f'{k}|fps'])
        k3, fk, fk2, _ = F36.masks(vis, T[f'{k}|speed'], fps, T[f'{k}|still'], unk)
        R, C, t, _ = sim_pose(q)
        B, tot = build(q, rows, on, trk, vis, unk, k3, fk, fk2, R, C, t, fps, f'{N}/t43b/out/{k}_S.emask_lg.npz', lambda b: {})
        ALLB += B; RECS[q] = tot
    return ALLB, RECS


def summary(SET, B, RECS):
    c = lambda f: sum(1 for b in B if f(b))
    ag = min((r['st_agree'] for r in RECS.values()), default=1.0)
    print(f'{SET}: recs {len(RECS)} births {len(B)} | right {c(lambda b: b["label"] == "right")} wrong {c(lambda b: b["label"] == "wrong")} '
          f'unk/tie {c(lambda b: b["label"] in ("unk", "tie"))} | standing: right {c(lambda b: b["standing"] and b["label"] == "right")} '
          f'wrong {c(lambda b: b["standing"] and b["label"] == "wrong")} | with mask {c(lambda b: b["mask_idx"] is not None)} '
          f'| frames on lock: right-births {sum(b["n_on"] for b in B if b["label"] == "right")} aw in wrong-births {sum(b["n_aw"] for b in B if b["label"] == "wrong")} '
          f'| min st/trk agree {ag:.4f}', flush=True)


if __name__ == '__main__':
    sets = sys.argv[1:] or ALLSETS
    for SET in sets:
        B, RECS = twin(SET) if SET.startswith('twin') else sim(SET[4:])
        json.dump(B, open(f'{OUT}/births_{SET}.json', 'w'), default=float)
        json.dump(RECS, open(f'{OUT}/recs_{SET}.json', 'w'), default=float, indent=0)
        summary(SET, B, RECS)

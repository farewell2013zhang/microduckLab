"""builds hold69.py from t68/hold68.py (string patches; T69 flags default off -> identical to hold68)."""
s = open('../t68/hold68.py').read()
def R(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:70]); s = s.replace(a, b)
R('"""t68/hold68.py = t67/hold67.py', '"""t69/hold69.py = t68/hold68.py + T69 (design 055 §119): tex69 texture-statistics regions: TXS snap of held output masks, RQX\n'
  're-acquisition candidates = tex69 regions matched by region statistics vs the stored model, RQO light2 object required, RQSAT satellite\n'
  'line refused, STS slow-object T65 light -> unknown, CRV cover / reveal own-motion evidence for slow objects. All default off.\nt68/hold68.py = t67/hold67.py')
R("import bg66 as BG\n", "import bg66 as BG\nsys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t69'); import tex69 as TX\n")
# ---- T69 block (helpers) appended before def main
R("\ndef main():", '''
# ---------------- T69 tex69 helpers
HP.update(TXS=0, RQX=0, RQO=0, RQSAT=0, STS=0, CRV=0, TXM=12, CRL=3, CRN=2, RQV=0, CRB=0, CRS=0.0)
for kv in [x for x in os.environ.get('HP', '').split(',') if x]:
    k, v = kv.split('=')
    if k in HP: HP[k] = type(HP[k])(float(v))
TT.update(tx=0.0, txr=0.0, crv=0.0)
TXS_ = dict(snap=0, snap_rem=0, crv_calls=0, crv_mov=0, sts=0, rq_sat=0, rq_notobj=0, rqv=0, rqv_flat=0, rqv_ban=0, rqv_inh=0)


def _img(Hd, f, s):
    return Hd.clip.img(f) if s == 1 else cv2.imread(f'{C.M.RUNS}/{Hd.clip.tag}_frames/{f:06d}.jpg')


def tex_snap(Hd, g, mo):
    """T69 TXS: output mask snapped to the tex69 regions lying mostly inside it (crop segmentation, never grows)."""
    if not HP['TXS'] or mo.sum() < HP['MINPX']: return mo
    t0 = time.time(); y0, y1, x0, x1 = bbox(mo); d = int(max(HP['TXM'], 0.5 * np.sqrt(mo.sum())))
    y0, y1, x0, x1 = max(0, y0 - d), min(H, y1 + d), max(0, x0 - d), min(W, x1 + d)
    S = TX.segment(np.ascontiguousarray(Hd.clip.img(g)[y0:y1, x0:x1]), TX.palette(Hd.clip))
    sn, nrem = TX.snap(S, mo[y0:y1, x0:x1]); out = np.zeros_like(mo); out[y0:y1, x0:x1] = sn
    TXS_['snap'] += 1; TXS_['snap_rem'] += nrem; TT['tx'] += time.time() - t0
    return out


def tex_model(Hd, tr, AP):
    """T69 RQX: stored object model = s0 statistics of the verified object px (anchor + last confirmed frames, scale s of the anchor);
    the model's own spread over these frames = its frame-to-frame variability (noise baseline of the object)."""
    s = AP['s']; pal = TX.palette(Hd.clip); us = []; ns = []
    for f in sorted(set([AP['f0']] + sorted(tr)[-6:])):
        m = _up(AP['m0'] if f == AP['f0'] else tr[f], s)
        if m.sum() < 4: continue
        y0, y1, x0, x1 = bbox(m); y0, x0 = max(0, y0 - 2), max(0, x0 - 2); y1, x1 = y1 + 2, x1 + 2
        im = _img(Hd, f, s)[y0:y1, x0:x1]; ci, gi, _ = TX.features(np.ascontiguousarray(im), pal); F = TX.onehot(ci, gi, len(pal))
        u, n = TX.mask_desc(F, m[y0:y1, x0:x1], len(pal)); us.append(u); ns.append(n)
    if not us: return None
    U = np.array(us); mu = U.mean(0); nu = float(np.mean([TX.dist(u, mu) for u in U])) if len(U) > 1 else 0.0
    return dict(u=mu, nu=nu, n=float(np.mean(ns)))


def tex_cands(Hd, g, s, wy0, wy1, wx0, wx1):
    """T69 RQX: tex69 regions of the search window (holes filled = enclosed parts belong to the region)."""
    S = TX.segment(np.ascontiguousarray(_img(Hd, g, s)[wy0:wy1, wx0:wx1]), TX.palette(Hd.clip)); return S


def cover_rev(Hd, g, k, mg):
    """T69 CRV: cover / reveal between g and k (rotation-warped into g) in a crop around the mask."""
    t0 = time.time(); clip = Hd.clip; pal = TX.palette(clip); nc = len(pal)
    y0, y1, x0, x1 = bbox(mg); d = 18; y0, y1, x0, x1 = max(0, y0 - d), min(H, y1 + d), max(0, x0 - d), min(W, x1 + d)
    Hm = homog(clip, k, g, 1); Ik = cv2.warpPerspective(clip.img(k), Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    val = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
    Fg = TX.onehot(*TX.features(np.ascontiguousarray(clip.img(g)[y0:y1, x0:x1]), pal)[:2], nc)
    Fk = TX.onehot(*TX.features(np.ascontiguousarray(Ik[y0:y1, x0:x1]), pal)[:2], nc)
    vv = cv2.erode(val[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if HP['CRB']:
        # contact band only: at the object's ground contact the object and the floor are at the same depth, so camera translation (parallax,
        # not removed by the rotation-only warp) cannot create cover / reveal there; on the upper sides it can (static box edges)
        oy0, oy1, _, _ = bbox(mg); cut = oy1 - max(2.0, 0.3 * (oy1 - oy0))
        vv &= (np.arange(y0, y1) >= cut)[:, None]
    v, dtl = TX.cover_reveal(Fg, Fk, nc, mg[y0:y1, x0:x1], vv, shk=HP['CRS'])
    TXS_['crv_calls'] += 1; TXS_['crv_mov'] += v == 'moving'; TT['crv'] += time.time() - t0
    return v, dtl


def main():''')
# ---- snap of held output masks
R("""        mo = out_mask(mg, rb)
        if HP['SHO'] and rb""", """        mo = out_mask(mg, rb)
        if HP['TXS']: mo = tex_snap(Hd, g, mo)
        if HP['SHO'] and rb""")
R("out[g] = out_mask(mk, rb); tr2 = dict(tr)", "out[g] = tex_snap(Hd, g, out_mask(mk, rb)) if HP['TXS'] else out_mask(mk, rb); tr2 = dict(tr)")
# ---- STS: slow object -> T65 light verdict = unknown
R("""            lt, lw = light_check(Hd, g, mg, excl, v); LV.append((int(g), lw))""",
"""            lt, lw = light_check(Hd, g, mg, excl, v)
            if HP['STS'] and lt:
                hb_ = [h for h in P if 0 < (g - h) * direction <= 8]
                dd_ = 2 * np.sqrt(mg.sum() / np.pi)
                if hb_ and np.linalg.norm(P[g] - P[max(hb_, key=lambda h: (g - h) * direction)]) < dd_:
                    lt = False; lw = lw + ' slow->unknown'; TXS_['sts'] += 1
            LV.append((int(g), lw))""")
# ---- CRV: cover / reveal motion evidence for slow objects
R("""            if pxs: mv0 = False
""", """            if pxs: mv0 = False
            if HP['CRV'] and not mv0 and not pxs and v2 != 'light' and len(held) % HP['CRN'] == 0:
                hb_ = [h for h in P if 0 < (g - h) * direction <= 8]; dd_ = 2 * np.sqrt(mg.sum() / np.pi)
                k_ = g - HP['CRL'] * direction
                if hb_ and np.linalg.norm(P[g] - P[max(hb_, key=lambda h: (g - h) * direction)]) < dd_ and 0 <= k_ < clip.n:
                    cv_, cd_ = cover_rev(Hd, g, k_, mtpl)
                    if cv_ == 'moving': mv0 = True; pmv = True; info.append((g, 'cover/reveal', cd_))
""")
# ---- RQ: tex69 candidates + region-statistics match, RQO, RQSAT
R("""    X0 = Hd.lab(AP['f0'], s)[m0s];""", """    TM = tex_model(Hd, tr, AP) if HP['RQX'] else None
    if HP['RQX'] and TM is None: return None, 'no tex model'
    X0 = Hd.lab(AP['f0'], s)[m0s];""")
R("""        nc, lb, stt, _ = cv2.connectedComponentsWithStats(olx.astype(np.uint8), 8)
        cands = []""", """        if HP['RQX']:
            t1 = time.time(); SX = tex_cands(Hd, g, s, wy0, wy1, wx0, wx1); TT['txr'] += time.time() - t1
            lb = SX['lab'] + 1; lb[exs] = 0; nc = SX['n'] + 1
            stt = np.zeros((nc, 5), int); stt[:, 4] = np.bincount(lb.ravel(), minlength=nc)
            for i in range(1, nc):
                if stt[i, 4]:
                    ys_, xs_ = np.nonzero(lb == i); stt[i, :4] = (xs_.min(), ys_.min(), xs_.max() - xs_.min() + 1, ys_.max() - ys_.min() + 1)
        else: nc, lb, stt, _ = cv2.connectedComponentsWithStats(olx.astype(np.uint8), 8)
        cands = []""")
R("""            cc = 1.0 - float(np.minimum(pcl, P0).sum()) + 0.5 * float(np.median(D_.min(1))) / HP['TC']""",
"""            cc = 1.0 - float(np.minimum(pcl, P0).sum()) + 0.5 * float(np.median(D_.min(1))) / HP['TC']
            if HP['RQX']:
                # region statistics vs the stored model, in units of the model's own variability (+ sampling floor of the smaller sample)
                uc_, nn_ = TX.mask_desc(SX['F'], cm, SX['nc'])
                cc = TX.dist(uc_, TM['u']) / max(TX.P['KM'] * TM['nu'], TX.floor_(min(nn_, TM['n'])), 0.05)""")
R("""c1['cc'] <= HP['RQCC']):""", """c1['cc'] <= (1.0 if HP['RQX'] else HP['RQCC'])):""")
R("""        if v2 == 'light': why = 'light ' + d2[:40]; RQS['refused']['light'] = RQS['refused'].get('light', 0) + 1; continue""",
"""        if v2 == 'light': why = 'light ' + d2[:40]; RQS['refused']['light'] = RQS['refused'].get('light', 0) + 1; continue
        if HP['RQO'] and v2 != 'object': why = 'light2 not object ' + d2[:30]; TXS_['rq_notobj'] += 1; continue
        if HP['RQSAT'] and confi is not None and sat_geom(k_, confi.get(g, []), oi): why = 'satellite line'; TXS_['rq_sat'] += 1; continue""")
# ---- RQV (dev r2): static test of a re-acquisition candidate only on its px that were NOT covered by the object itself in the comparison
# frames (fe, lm): px revealed by the departing object cannot say static or moving (unknown is not evidence); flat zones: outline test
R("""                rs = BG.check(clip, g, c['m'], np.zeros(2), excl=excl, nbforce=[(-1, fe)] + ([(-1, lm)] if lm is not None and lm < fe - 2 else []))
                TT['rqc'] += time.time() - t1
                c['st'] = bool(rs.get('why') == 'ok' and rs['nbg'] >= HP['GLB'] * c['m'].sum() and rs['nmov'] < 0.2 * c['m'].sum())""",
"""                mt_ = c['m']
                if HP['RQV']:
                    cov_ = np.zeros_like(mt_)
                    for f_, mf_ in [(fe, me)] + ([(lm, tr.get(lm))] if lm is not None and lm < fe - 2 else []):
                        if mf_ is None or not mf_.any(): continue
                        cov_ |= _dil(cv2.warpPerspective(mf_.astype(np.uint8), homog(clip, f_, g, 1), (C.W, C.H), flags=cv2.INTER_NEAREST) > 0, 2)
                    if (mt_ & ~cov_).sum() >= max(4, 0.3 * mt_.sum()): mt_ = mt_ & ~cov_
                    TXS_['rqv'] += int(mt_.sum() < c['m'].sum())
                rs = BG.check(clip, g, mt_, np.zeros(2), excl=excl, nbforce=[(-1, fe)] + ([(-1, lm)] if lm is not None and lm < fe - 2 else []))
                TT['rqc'] += time.time() - t1
                c['st'] = bool(rs.get('why') == 'ok' and rs['nbg'] >= HP['GLB'] * mt_.sum() and rs['nmov'] < 0.2 * mt_.sum())
                # RQV: a flat (untextured) zone is testable only at its outline; static outline px with (almost) no moving px = static too
                if HP['RQV'] and not c['st'] and rs.get('why') == 'ok' and rs['nbg'] >= 20 and rs['nmov'] < 0.1 * rs['nbg']:
                    c['st'] = True; TXS_['rqv_flat'] += 1
                # a spot already shown to be static structure in this search stays static unless it now shows own motion
                inh_ = False
                if HP['RQV'] and not c['st'] and rs.get('why') == 'ok' and rs['nmov'] < max(5, 0.1 * mt_.sum()):
                    for bb in bans:
                        if not bb.get('ss'): continue
                        wb = cv2.warpPerspective(bb['m'].astype(np.uint8), homog(clip, bb['f'], g, 1), (C.W, C.H), flags=cv2.INTER_NEAREST) > 0
                        if (wb & c['m']).sum() >= 0.5 * c['m'].sum(): c['st'] = True; inh_ = True; TXS_['rqv_inh'] += 1; break""")
R("""                c['far'] = bool(np.hypot(*(_cen(c['m']) - pw)) > HP['RQNR'] * d + 2)
            return c['st']""", """                c['far'] = bool(np.hypot(*(_cen(c['m']) - pw)) > HP['RQNR'] * d + 2)
                # the candidate's px that were visible (not under the object) at fe are static -> it is not the object stopped there (the object
                # occupied other px at fe): static structure, revealed by the departing object
                if HP['RQV'] and c['st'] and (mt_.sum() < c['m'].sum() or inh_): c['far'] = True
                if HP['RQV'] and c['st'] and c['far']:
                    # static structure stays static while its spot shows no change: ban it for the rest of the dormant search
                    bans.append(dict(f=int(g), m=c['m'].copy(), live=True, ss=True)); TXS_['rqv_ban'] += 1
            return c['st']""")
# ---- timings / stats
R("""{TT['rq']:.2f} {TT['rqc']:.2f} {TT['rqall']:.2f}\\n")""", """{TT['rq']:.2f} {TT['rqc']:.2f} {TT['rqall']:.2f} {TT['tx']:.2f} {TT['txr']:.2f} {TT['crv']:.2f}\\n")""")
R("""dg=DGS, rq=RQS), fh)""", """dg=DGS, rq=RQS, tx=dict(TXS_)), fh)""")
R("""        DGS.clear(); DGS['win'] = 0;""", """        for k_ in TXS_: TXS_[k_] = 0
        DGS.clear(); DGS['win'] = 0;""")
R("print(f'hold68 {st}", "print(f'hold69 {st}")
R("Bd['hold68'] = dict(HP)", "Bd['hold69'] = dict(HP)")
import sys as _s
open(_s.argv[1] if len(_s.argv) > 1 else 'hold69.py', 'w').write(s)
print('ok')

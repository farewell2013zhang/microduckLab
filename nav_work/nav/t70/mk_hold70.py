"""builds t70/hold70.py from t69/hold69.py (string patches; T70 flags default off -> identical to hold69).
T70 (design 055 §120): CRM many-lag cover/reveal vs the boundary's own static parallax (replaces CRV when on), MRG attached-piece merge /
motion split of the output mask, SAV stop rule validity (the spot must be shown free of the object), TR70 per-frame trace (debug only)."""
import os
D = os.path.dirname(os.path.abspath(__file__))
s = open(f'{D}/../t69/hold69_r1.py').read()   # r1 = code of final_T69 (hold69.py = r2 differs: its RQV=0 overwrote the T68 RQV=0.5)
def R(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:70]); s = s.replace(a, b)
R('"""t69/hold69.py = t68/hold68.py', '"""t70/hold70.py = t69/hold69.py + T70 (design 055 §120): CRM many-lag cover / reveal against the boundary\'s own static\n'
  'parallax, MRG attached moving pieces merged / motion split, SAV stop-rule validity. All default off (= hold69).\nt69/hold69.py = t68/hold68.py')
R("import tex69 as TX\n", "import tex69 as TX\nsys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t70'); import t70lib as T7\n")
# ---- trace (debug; only when env TR70 is set; no effect on outputs)
R("        if HP['MOVE']:\n            mv0 = moving(clip, TRK, S, g, direction, cache)\n",
  "        if HP['MOVE']:\n            mv0 = moving(clip, TRK, S, g, direction, cache); _tr = dict(g=int(g), d=direction, f0=int(f0), mov=mv0, v2=v2)\n")
R("                if wz is not None and wz[0]: mv0 = True; info.append((g, 'scale', [(q[0], round(q[1], 3), q[2]) for q in wz[1]]))\n",
  "                if wz is not None and wz[0]: mv0 = True; info.append((g, 'scale', [(q[0], round(q[1], 3), q[2]) for q in wz[1]]))\n                _tr['scale'] = None if wz is None else bool(wz[0])\n")
R("            if pxs: mv0 = False\n", "            if pxs: mv0 = False\n            _tr['pxs'] = pxs\n")
R("                    cv_, cd_ = cover_rev(Hd, g, k_, mtpl)\n", "                    cv_, cd_ = cover_rev(Hd, g, k_, mtpl); _tr['crv'] = (cv_, cd_)\n")
R("            mv = bool(mv0) and pmv; pmv = bool(mv0)   # persistent: 2 consecutive frames\n",
  "            mv = bool(mv0) and pmv; pmv = bool(mv0)   # persistent: 2 consecutive frames\n            _tr['mv0'] = bool(mv0); _tr['mv'] = mv; _tr['P'] = [round(float(x), 2) for x in P[g]]; _tr['A'] = A[g]; T7.TRC.append(_tr)\n")
R("                    rs_ = BG.check(clip, g, mg, v, excl=excl, nbforce=hs) if L_ <= 3 * BG.BP['LMAX'] else {}\n",
  "                    rs_ = BG.check(clip, g, mg, v, excl=excl, nbforce=hs) if L_ <= 3 * BG.BP['LMAX'] else {}\n"
  "                    _tr['stop'] = dict(hs=hs, L=L_, vl=[round(float(x), 2) for x in vlast], why=rs_.get('why'), nbg=rs_.get('nbg'), nmov=rs_.get('nmov'), a=int(mg.sum()), lm=int(last_mov))\n")
R("        with open(f'{OUT}/bgstat_{tag}.json', 'w') as fh:",
  "        if os.environ.get('TR70'):\n            with open(os.environ['TR70'], 'a') as fh:\n                for q in T7.TRC: fh.write(json.dumps(dict(q, tag=tag), default=str) + '\\n')\n        T7.TRC.clear()\n"
  "        with open(f'{OUT}/bgstat_{tag}.json', 'w') as fh:")
# ---- T70 flags (new names asserted unused in hold69)
for k in ('CRM', 'MRG', 'STP', 'SLC', 'SOV'): assert f"{k}=" not in s and f"'{k}'" not in s, k
R("HP.update(TXS=0, RQX=0, RQO=0, RQSAT=0, STS=0, CRV=0, TXM=12, CRL=3, CRN=2)\n",
  "HP.update(TXS=0, RQX=0, RQO=0, RQSAT=0, STS=0, CRV=0, TXM=12, CRL=3, CRN=2)\nHP.update(CRM=0, MRG=0, STP=0, SLC=1.0, SOV=0.2)\n")
# item 1: CRM replaces the CRV verdict when on (same call site / conditions)
R("                    cv_, cd_ = cover_rev(Hd, g, k_, mtpl); _tr['crv'] = (cv_, cd_)\n",
  "                    if HP['CRM']: t0 = time.time(); cv_, cd_ = T7.crm(clip, g, mtpl, direction, excl); TT['crv'] += time.time() - t0\n"
  "                    else: cv_, cd_ = cover_rev(Hd, g, k_, mtpl)\n                    _tr['crv'] = (cv_, cd_)\n")
R("            if HP['CRV'] and not mv0 and not pxs", "            if (HP['CRV'] or HP['CRM']) and not mv0 and not pxs")
# item 2: MRG on the output mask of held frames
R("        if HP['TXS']: mo = tex_snap(Hd, g, mo)\n",
  "        if HP['TXS']: mo = tex_snap(Hd, g, mo)\n        if HP['MRG']: mo, _mi = T7.merge_split(clip, g, mo, v, excl, MRH)\n")
R("    HM = dict(tr); L2 = []; v2 = 'unknown'; rb = None; SHOL = []; ndg = 0\n",
  "    HM = dict(tr); L2 = []; v2 = 'unknown'; rb = None; SHOL = []; ndg = 0; MRH = []; TMs = {}\n")
# item 3: STP stop rule (user 2026-12-29): positive static evidence of the object's own px does not end the hold at once (the 3 s still
# counter from the last positive motion keeps running); the hold ends at once only when it positively slipped off the object (static AND
# the region statistics no longer match the stored object model). Evidence frames of the static-after-stop test must be shown free of
# the object (its own known mask there, warped to g, overlaps < SOV of the mask); speed over 8 frames of the track instead of one step.
R("                if nstop % 5 == 0 and vlast is not None and np.hypot(*vlast) > BG.BP['MINV']:\n"
  "                    t0 = time.time(); dd_ = 2 * np.sqrt(mg.sum() / np.pi); L_ = int(np.ceil((dd_ + BG.BP['LMARG']) / np.hypot(*vlast)))\n"
  "                    hs = [(-1, last_mov - L_), (-1, last_mov - int(1.5 * L_))]\n",
  "                if HP['STP'] and last_mov - 8 in P and last_mov in P: vlast = (P[last_mov] - P[last_mov - 8]) / 8.0\n"
  "                if nstop % 5 == 0 and vlast is not None and np.hypot(*vlast) > BG.BP['MINV']:\n"
  "                    t0 = time.time(); dd_ = 2 * np.sqrt(mg.sum() / np.pi); L_ = int(np.ceil((dd_ + BG.BP['LMARG']) / np.hypot(*vlast)))\n"
  "                    hs = [(-1, last_mov - L_), (-1, last_mov - int(1.5 * L_))]\n"
  "                    if HP['STP']: hs = stp_frames(clip, g, mg, last_mov, L_, TRK, tr)\n")
R("                    if rs_.get('why') == 'ok' and rs_['nbg'] >= HP['GLB'] * mg.sum() and rs_['nmov'] < 0.2 * mg.sum():\n                        held[g] = mo\n",
  "                    if HP['STP'] and rs_.get('why') == 'ok' and rs_['nbg'] >= HP['GLB'] * mg.sum() and rs_['nmov'] < 0.2 * mg.sum():\n"
  "                        cc_ = slip_cc(Hd, tr, AP, g, mg, TMs); _tr['slip'] = cc_; STPS['static'] += 1\n"
  "                        if cc_ is None or cc_ <= HP['SLC']: rs_ = {}; STPS['cont'] += 1\n"
  "                    if rs_.get('why') == 'ok' and rs_['nbg'] >= HP['GLB'] * mg.sum() and rs_['nmov'] < 0.2 * mg.sum():\n                        held[g] = mo\n")
R("\ndef main():", open(f'{D}/stp70_block.py').read() + "\ndef main():")
R("        with open(f'{OUT}/bgstat_{tag}.json', 'w') as fh: json.dump(dict(held=BS, conf=BC, dh=DHS, dg=DGS, rq=RQS, tx=dict(TXS_)), fh)",
  "        with open(f'{OUT}/bgstat_{tag}.json', 'w') as fh: json.dump(dict(held=BS, conf=BC, dh=DHS, dg=DGS, rq=RQS, tx=dict(TXS_), t70=dict(T7.ST, **STPS)), fh)\n"
  "        for k_ in T7.ST: T7.ST[k_] = 0\n        for k_ in STPS: STPS[k_] = 0")
R("{TT['tx']:.2f} {TT['txr']:.2f} {TT['crv']:.2f}\\n\")", "{TT['tx']:.2f} {TT['txr']:.2f} {TT['crv']:.2f} {T7.ST['crm_t']:.2f} {T7.ST['mrg_t']:.2f}\\n\")")
open(f'{D}/hold70.py', 'w').write(s)
print('hold70.py written', len(s))

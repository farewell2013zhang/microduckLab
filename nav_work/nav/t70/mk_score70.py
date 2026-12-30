"""builds t70/dsc70.py (from t66/dsc61e.py) and t70/score70.py (from t69/score69.py): env ALLF=1 scores ALL chunk frames (twin/sim: pok and
not truth-clipped, as before) instead of the case windows; the windowed frames are reported too (EVW), so false_all - false = frames outside
the windows. DRAWX=dir draws only the false frames outside the windows. Nothing else changed."""
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
s = open(f'{N}/t66/dsc61e.py').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
R("    ev = sorted(ev)\n    if not ev: continue\n",
  "    evw = sorted(ev); EVW[tag] = evw\n    if os.environ.get('ALLF'): ev = {f for f in FRS[1] if f in FRS[0] and f < len(S['pok']) and S['pok'][f] and not CL.clipped(tag, f)}\n    ev = sorted(ev)\n    if not ev: continue\n")
R("lines = []; newmiss = []", "EVW = {}; lines = []; newmiss = []")
R("        if st or st0: lines.append(", "        if os.environ.get('DRAWX') and r['false'] and f not in set(EVW[tag]):\n"
  "            os.makedirs(os.environ['DRAWX'], exist_ok=True); pan = DR.panel(clip.img(f), r['regs'], r['tmh'], [f'{os.environ.get(\"VNAME\", \"\")} {tag} f{f}: false outside the case windows', 'red = false region'], r['bl'], wrong=r['wrong'], own=r['ownm'])\n"
  "            cv2.imwrite(f\"{os.environ['DRAWX']}/false_all_{tag}_{f}.jpg\", pan, [cv2.IMWRITE_JPEG_QUALITY, 80])\n"
  "        if st or st0: lines.append(")
R("fobj=[x[:4] for x in FOBJ if x[4] == 1],", "fobj=[x[:4] for x in FOBJ if x[4] == 1], evw=EVW, falsef=[(t_, f_) for d_, t_, f_, h_, m_, k_, fl_, o_ in FRJ if d_ == 1 and fl_],")
open(f'{N}/t70/dsc70.py', 'w').write(s)
s = open(f'{N}/t69/score69.py').read()
R('D = f"{N}/t69"', 'D = f"{N}/t70"')
R("            for f, v in c['frames'].items(): FR[f] = [p for _, p in v]\n", "            for f, v in c['frames'].items(): FR[f] = [p for _, p in v]; FID[(tag, f)] = [o for o, _ in v]\n")
R("        ev = sorted(ev); pt = dict(", "        EVW[tag] = sorted(ev)\n        if os.environ.get('ALLF'): ev = set(FR)\n        ev = sorted(ev); pt = dict(")
R("            for m in regs:\n                ms = m & ~NE; a = m.sum()", "            for ri_, m in enumerate(regs):\n                ms = m & ~NE; a = m.sum()")
R("                        isfalse = True; wrong.append(m)\n", "                        isfalse = True; wrong.append(m); FIDS.append((tag, int(f), int(FID[(tag, f)][ri_]), int(f in set(EVW[tag]))))\n")
R("            if DRAW and (isfalse or kind or isosh):", "            if os.environ.get('DRAWX') and isfalse and f not in set(EVW[tag]):\n"
  "                img = cv2.imread(f'{R}/t53/runs/{tag}_frames/{f:06d}.jpg'); os.makedirs(os.environ['DRAWX'], exist_ok=True)\n"
  "                cv2.imwrite(f\"{os.environ['DRAWX']}/false_all_{tag}_{f:06d}.jpg\", DR.panel(img, regs, tmh, [f'{DET} {tag} f{f}: false outside the case windows', 'red = false region'], [b[3] for b in blobs], neu=neu, wrong=wrong, own=ownm))\n"
  "            if DRAW and (isfalse or kind or isosh):")
R("def main():\n", "FID = {}; FIDS = []; EVW = {}\ndef main():\n")
R("    json.dump(sm, open(f'{RES}/score61_{SET}_{DET}.json', 'w'), indent=1, default=int)\n",
  "    sm['fids'] = FIDS\n    json.dump(sm, open(f'{RES}/score61_{SET}_{DET}.json', 'w'), indent=1, default=int)\n")
open(f'{N}/t70/score70.py', 'w').write(s)
print('ok')

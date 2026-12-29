"""make trk_r34.py (twin, from t30/trk_r30.py) and trk_s34.py (sim, from t31b/trk_s31b.py) with the T34 static-memory hooks."""
import sys
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
def patch(src, dst, doc, sim):
    s = open(src).read()
    rep = [
        ("import trust30 as trust13, tof29\n",
         "import trust30 as trust13, tof29\nsys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); import smem34\ntof29.CACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/cache_tof'\n"
         ),
        ("    rel, stp, gap = fr['rel'], fr['stp'], fr['gap']\n",
         "    rel, stp, gap = fr['rel'], fr['stp'], fr['gap']\n    if SM is not None: SM.step(fr)   # T34\n"),
        ("        if TR is not None: TR.nraw_m = no['mask']   # T28: raw net mask (before the epi gate) for the frame noise unit\n",
         "        if TR is not None: TR.nraw_m = no['mask']   # T28: raw net mask (before the epi gate) for the frame noise unit\n        _smraw = no['mask']   # T34\n"),
        ("        no = dict(no); no['mask'] = mm\n    nn += 1\n",
         "        no = dict(no); no['mask'] = mm\n        if SM is not None:   # T34 static-object memory\n            _ts = time.perf_counter(); no, scs = SM.net(_smraw, no, scs, fr, i); T['sm'] = (time.perf_counter() - _ts) * 1000\n    nn += 1\n"),
        ("    dr = trk.drops; dd = [k for k in dr if dr[k] != prev_drops.get(k, 0)]; prev_drops = dr\n",
         "    dr = trk.drops; dd = [k for k in dr if dr[k] != prev_drops.get(k, 0)]; prev_drops = dr\n    if SM is not None: SM.end(st, trk, TR)   # T34\n"),
        ("lock_id = 0; was_track = False; was_track_a = False\n",
         "SM = smem34.StaticMem(K, TR) if os.environ.get('SMEM', '0') != '0' else None   # T34\n"
         "if SM is not None and SM.tof and TR is not None: TR.Tf = tof29.rec(tag); TR.K29 = K\n"
         "if SM is not None and os.environ.get('SMLOG', '1') == '1': SM.open_log(f'{OD}/{tag}.sm_{suf}.jsonl')\n"
         "lock_id = 0; was_track = False; was_track_a = False\n"),
        ("out.close()\n", "out.close()\nif SM is not None: SM.close(f'{OD}/{tag}.smsum_{suf}.json'); print('N34', SM.n, flush=True)   # T34\n"),
    ]
    if sim:
        rep.append(("import sim31\n", "import sim31\nsys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); import sim34  # noqa (adds the long34 domain to sim31)\n"))
        rep.append(("'/Users/samsung-pc/MicroduckLab/nav_work/nav/t31b/out'", "'/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/out'"))
    else:
        rep.append(("'/Users/samsung-pc/MicroduckLab/nav_work/nav/t30/out'", "'/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/out'"))
    for a, b in rep:
        assert s.count(a) == 1, (dst, a[:60], s.count(a)); s = s.replace(a, b)
    open(dst, 'w').write(doc + s)
patch(f'{N}/t30/trk_r30.py', f'{N}/t34/trk_r34.py', '"""t34/trk_r34.py = t30/trk_r30.py + T34 static-object memory (t34/smem34.py, SMEM=Ts; off = trk_r30 = c3m3), OUTD default t34/out, ToF cache t34/cache_tof."""\n', False)
patch(f'{N}/t31b/trk_s31b.py', f'{N}/t34/trk_s34.py', '"""t34/trk_s34.py = t31b/trk_s31b.py + T34 static-object memory (SMEM; off = c3m3), + long34 sim domain (sim34), OUTD default t34/out."""\n', True)
print('ok')

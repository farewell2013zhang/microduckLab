"""make t35/trk_r35.py (twin, from t34/trk_r34.py), t35/trk_s35.py (sim, from t34/trk_s34.py), sc35.py, score_h35.py with the T35 edge-hold hooks (eh35, EH=...; off = c3m3)."""
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
def patch(src, dst, doc, rep):
    s = open(src).read()
    for a, b in rep:
        assert s.count(a) == 1, (dst, a[:60], s.count(a)); s = s.replace(a, b)
    open(dst, 'w').write(doc + s)
H = [
    ("if SM is not None and os.environ.get('SMLOG', '1') == '1': SM.open_log(f'{OD}/{tag}.sm_{suf}.jsonl')\n",
     "if SM is not None and os.environ.get('SMLOG', '1') == '1': SM.open_log(f'{OD}/{tag}.sm_{suf}.jsonl')\n"
     "sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t35'); import eh35   # T35\n"
     "EH = eh35.EdgeHold(K, TR) if os.environ.get('EH', '0') != '0' else None\n"
     "if EH is not None and os.environ.get('EHLOG', '1') == '1': EH.open_log(f'{OD}/{tag}.eh_{suf}.jsonl')\n"),
    ("    st, u, v, sc, half = trk.update(", "    if EH is not None: EH.gate(rn)   # T35 no-fresh-lock guard\n    st, u, v, sc, half = trk.update("),
    ("        T['tr'] = T.get('tr', 0) + (time.perf_counter() - t0) * 1000\n",
     "        T['tr'] = T.get('tr', 0) + (time.perf_counter() - t0) * 1000\n"
     "    if EH is not None:   # T35 object-level edge / position hold\n"
     "        _te = time.perf_counter(); st, u, v, half, trs = EH.post(st, u, v, half, trs, trk, no, rgb, Hm, fr, i); T['eh'] = (time.perf_counter() - _te) * 1000\n"),
    ("if SM is not None: SM.close(", "if EH is not None: EH.close(f'{OD}/{tag}.ehsum_{suf}.json'); print('N35', EH.n, flush=True)   # T35\nif SM is not None: SM.close("),
    ("OD = os.environ.get('OUTD', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/out')", "OD = os.environ.get('OUTD', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t35/out')"),
]
patch(f'{N}/t34/trk_r34.py', f'{N}/t35/trk_r35.py', '"""t35/trk_r35.py = t34/trk_r34.py + T35 edge hold (t35/eh35.py, EH=...; off = c3m3 with SMEM off), OUTD default t35/out."""\n', H)
patch(f'{N}/t34/trk_s34.py', f'{N}/t35/trk_s35.py', '"""t35/trk_s35.py = t34/trk_s34.py + T35 edge hold (EH; off = c3m3), OUTD default t35/out."""\n', H)
patch(f'{N}/t34/sc34.py', f'{N}/t35/sc35.py', '"""t35/sc35.py = t34/sc34.py reading t35/out, writing t35/sc."""\n',
      [("T31 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'", "T31 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t35'")])
patch(f'{N}/t34/score_h34.py', f'{N}/t35/score_h35.py', '# t35/score_h35.py = t34/score_h34.py writing t35/sc.\n',
      [("OUT20 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/sc'", "OUT20 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t35/sc'")])
print('ok')

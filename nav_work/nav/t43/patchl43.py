"""t43/patchl43.py: T43 EMO hook in t34/trk_live34.py (writes .new; caller compiles and mv's atomically)."""
fn = 't34/trk_live34.py'; s = open(fn).read(); assert 'EMO' not in s
a = "BS = None; BSTOFL = None"
assert s.count(a) == 1
s = s.replace(a, "EMO = None   # T43 EMO=log | gate spec (t43/emo43.py, t43/gate43.py): colour-edge motion verification of locks; default off\n"
                 "if os.environ.get('EMO'):\n"
                 "    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import emo43; EMO = emo43.EMO(os.environ['EMO'], K, '')\n" + a, 1)
b = "  if FXA is not None and FXA.drop_next:"
assert s.count(b) == 1
s = s.replace(b, "  if EMO is not None and EMO.drop_next:   # T43: a rejected / ended lock -> the tracker drops it (a re-lock gets a new id)\n"
                 "      trk.force_drop('emo'); EMO.drop_next = False; was_track = False\n" + b)
c = "      bs_ms = (time.perf_counter() - _tb) * 1000\n"
assert s.count(c) == 1
s = s.replace(c, c + "  em_ms = None\n"
                     "  if EMO is not None:   # T43 EMO (output + drop on reject / end); evidence on the tracker's own lock (was_track), past frames only\n"
                     "      _te = time.perf_counter(); _om = trk.object_mask if was_track else None; _bb = None\n"
                     "      if _om is not None and _om.any(): _ys, _xs = np.nonzero(_om); _bb = [int(_xs.min()), int(_ys.min()), int(_xs.max()), int(_ys.max())]\n"
                     "      if not EMO.frame(sent, sim_t, gap, rel_sens, stp, normal, height, rgb, was_track, lock_id, _om, _bb, u, v, Rc) and track: st = 'emo'; track = False\n"
                     "      em_ms = (time.perf_counter() - _te) * 1000\n")
d = "({'bs_ms': None if bs_ms is None else round(bs_ms, 2)} if BS is not None else {})"
assert s.count(d) == 1
s = s.replace(d, d + " | ({'em_ms': None if em_ms is None else round(em_ms, 2)} if EMO is not None else {})")
e = "if FXA is not None: json.dump("
assert s.count(e) == 1
s = s.replace(e, "if EMO is not None: print('T43 EMO', os.environ['EMO'], EMO.close(), flush=True)\n" + e)
open(fn + '.new', 'w').write(s); print('ok')

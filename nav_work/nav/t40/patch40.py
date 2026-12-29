"""t40/patch40.py: insert the T40 BSCORE hooks into the offline / sim trackers (idempotent check: refuses if already patched)."""
import sys, re
for fn, tofexpr in (('t28/trk_r28.py', "(__import__('tof29').rec(tag) if os.environ.get('BS_TOF', '1') == '1' else None)"),
                    ('t31/trk_s31.py', 'None'), ('t34/trk_s34.py', 'None')):
    s = open(fn).read()
    assert 'BSCORE' not in s, fn
    a = "for fr in frames(tag, f0, f1):\n    i = fr['i']; T = {}\n"
    assert s.count(a) == 1, fn
    s = s.replace(a, "BS = None   # T40 BSCORE=MODEL:THR[:A] | log (t40/bscore40.py): unified lock-birth score, output only; default off\n"
                     "if os.environ.get('BSCORE'):\n"
                     "    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t40'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29'); import bscore40\n"
                     f"    BS = bscore40.from_env(os.environ, K, {tofexpr})\n" + a + "    bs_raw = None\n")
    b = "        mm, _nb, _nd = (trk.epi_gate("
    assert s.count(b) == 1, fn
    s = s.replace(b, "        bs_raw = no['mask']   # T40: raw net mask before the epi gate\n" + b)
    c = "    if TD is not None and not TD.ok(st == 'track', lock_id) and st == 'track': st = 'defer'   # T39 TURNDEF (output only)\n"
    assert s.count(c) == 1, fn
    s = s.replace(c, c + "    if BS is not None and not BS.frame(i, fr['sim_t'], fr['gap'], fr['rel'], fr['stp'], fr['normal'], fr['height'], st == 'track', lock_id, u, v, hbb, trk.lock_path, trs,\n"
                         "                                       int(trk.hits), bs_raw, scs if bs_raw is not None else None, fr.get('Rc'), fr.get('C')) and st == 'track': st = 'defer'   # T40 BSCORE (output only)\n")
    d = "\nout.close()\n"
    assert s.count(d) == 1, fn
    s = s.replace(d, d + "if BS is not None: print('T40 BSCORE', os.environ['BSCORE'], BS.close(), flush=True)\n")
    open(fn, 'w').write(s); print('patched', fn)

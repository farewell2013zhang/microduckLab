"""t43/patch43.py: insert the T43 EMO hooks into the offline / sim trackers (refuses if already patched)."""
for fn in ('t28/trk_r28.py', 't31/trk_s31.py', 't34/trk_s34.py'):
    s = open(fn).read()
    assert 'EMO' not in s, fn
    a = "for fr in frames(tag, f0, f1):\n    i = fr['i']; T = {}\n"
    assert s.count(a) == 1, fn
    s = s.replace(a, "EMO = None   # T43 EMO=log | gate spec (t43/emo43.py, t43/gate43.py): colour-edge motion evidence for locks; default off\n"
                     "if os.environ.get('EMO'):\n"
                     "    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import emo43\n"
                     "    EMO = emo43.EMO(os.environ['EMO'], K, tag)\n" + a +
                     "    if EMO is not None and EMO.drop_next:   # T43: a rejected / ended lock -> the tracker drops it (a re-lock gets a new id)\n"
                     "        trk.force_drop('emo'); EMO.drop_next = False; was_track = False\n")
    c = "and st == 'track': st = 'defer'   # T40 BSCORE (output only)\n"
    assert s.count(c) == 1, fn
    s = s.replace(c, c + "    if EMO is not None and not EMO.frame(i, fr['sim_t'], fr['gap'], fr['rel'], fr['stp'], fr['normal'], fr['height'], rgb, was_track, lock_id,\n"
                         "                                         trk.object_mask if was_track else None, hbb, u, v, fr.get('Rc')) and st == 'track': st = 'emo'   # T43 EMO\n")
    d = "\nout.close()\n"
    assert s.count(d) == 1, fn
    s = s.replace(d, d + "if EMO is not None: print('T43 EMO', os.environ['EMO'], EMO.close(), flush=True)\n")
    open(fn + '.new', 'w').write(s); print('patched', fn)

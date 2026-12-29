"""make t34/trk_live34.py from t29/trk_live29.py (c3m3 lineage, trust29) + the T34 static-object memory (t34/smem34.py, exactly as
offline trk_r34: SM.step every frame with the sensors' camera step (before MSF), SM.net on every net frame after the epi gate with the raw
mask (before the gate), SM.end after TR.post). SMEM=0 (default) = trk_live29. With SMTOF=1 the live ToF rows (tof29.TofLive, as T29) are
loaded and set on TR before SM.net (REPLAY: released up to frame sim_t + 0.02 = offline row_at window). Frames without a render sim time
(live, unstamped) skip SM.net (counted 'nosimt'). Nav drop -> new TR -> SM.TR updated (the memory itself is kept).
Row fields: sm_ms, smv = static blobs vetoed this frame [u, v, area4, id, obs, bb...] (SM log line); SM log OUT.sm.jsonl, summary OUT.smsum.json."""
import sys
src = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29/trk_live29.py'; dst = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/trk_live34.py'
s = open(src).read()
doc = '"""t34/trk_live34.py = t29/trk_live29.py + T34 static-object memory (made by t34/mkl34.py; see there). Header of trk_live29:\n'
rep = [
    ('"""t29/trk_live29.py', doc + 't29/trk_live29.py'),
    ("TOFON = os.environ.get('TOFV', '0') != '0' or os.environ.get('NUQ', '0') != '0'\n",
     "sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); import smem34   # T34\n"
     "SMON = os.environ.get('SMEM', '0') != '0'; SMTOF = SMON and os.environ.get('SMTOF', '0') == '1'\n"
     "TOFON = os.environ.get('TOFV', '0') != '0' or os.environ.get('NUQ', '0') != '0' or SMTOF\n"),
    ("TR = mk_tr()\nwas_track_a", 
     "TR = mk_tr()\n"
     "class _SmLog:   # T34: SM log file + the last line (row field smv)\n"
     "    def __init__(self, p): self.f = open(p, 'w'); self.last = None\n"
     "    def write(self, x): self.f.write(x); self.last = x\n"
     "    def close(self): self.f.close()\n"
     "SM = None; SMP = (OUT[:-len('.live.jsonl')] if OUT.endswith('.live.jsonl') else OUT) + '.sm'; NOSIMT = 0\n"
     "if SMON and TRI == 'py':\n"
     "    SM = smem34.StaticMem(K, TR); SM.log = _SmLog(SMP + '.jsonl'); print('T34 SM on: Ts', SM.ts, 'form', SM.form, 'tof', SM.tof, 'lk', SM.lk, flush=True)\n"
     "elif SMON: raise SystemExit('SMEM needs TRUST_IMPL=py')\n"
     "was_track_a"),
    ("trk = vpy.Tracker(np.ascontiguousarray(K)); was_track = False; ndrop += 1; TR = mk_tr()\n",
     "trk = vpy.Tracker(np.ascontiguousarray(K)); was_track = False; ndrop += 1; TR = mk_tr()\n"
     "                  if SM is not None: SM.TR = TR   # T34: memory kept, new trust object\n"),
    ("  rel_sens = None if gap else rel   # T28: the sensors' camera step of this frame (offline fr['rel'])\n",
     "  rel_sens = None if gap else rel   # T28: the sensors' camera step of this frame (offline fr['rel'])\n"
     "  sm_ms = None; smv = None\n"
     "  if SM is not None: SM.step(dict(gap=gap, rel=rel, stp=stp))   # T34 (sensors' step, before MSF; offline SM.step(fr))\n"),
    ("      if TR is not None and TRI == 'py': TR.nraw_m = no['mask']   # T28: raw net mask (before the epi gate) -> frame noise unit\n",
     "      if TR is not None and TRI == 'py': TR.nraw_m = no['mask']   # T28: raw net mask (before the epi gate) -> frame noise unit\n"
     "      _smraw = no['mask']   # T34\n"),
    ("          no = dict(no); no['mask'] = mm\n      else:\n          no = FX(no, ep, trk)\n",
     "          no = dict(no); no['mask'] = mm\n"
     "          if SM is not None:   # T34 static-object memory (as offline trk_r34)\n"
     "              if sim_t is None: NOSIMT += 1\n"
     "              else:\n"
     "                  _ts = time.perf_counter()\n"
     "                  if SM.tof and TOFL is not None:\n"
     "                      TOFL.update((sim_t + TOF_LIMIT) if REPLAY else None); TR.Tf = TOFL.Tf; TR.K29 = K\n"
     "                  SM.log.last = None\n"
     "                  no, scs = SM.net(_smraw, no, scs, dict(gap=gap, sim_t=sim_t, normal=normal, height=height, Rc=Rc, C=C, i=sent), sent)\n"
     "                  sm_ms = (time.perf_counter() - _ts) * 1000\n"
     "                  if SM.log.last is not None: smv = json.loads(SM.log.last)['s']\n"
     "      else:\n          no = FX(no, ep, trk)\n"),
    ("  track = st == 'track'\n  if track and not was_track: lock_id += 1\n",
     "  if SM is not None: SM.end(st, trk, TR)   # T34\n"
     "  track = st == 'track'\n  if track and not was_track: lock_id += 1\n"),
    ("'drops': trk.drops} | (", "'drops': trk.drops} | ({'sm_ms': None if sm_ms is None else round(sm_ms, 2), 'smv': smv} if SM is not None else {}) | ("),
    ("  if nproc % 300 == 0: out.flush(); print(nproc, 'frames, skipped', nskip, st, flush=True)\n",
     "  if nproc % 300 == 0:\n"
     "      out.flush(); print(nproc, 'frames, skipped', nskip, st, flush=True)\n"
     "      if SM is not None: SM.log.f.flush(); json.dump(dict(n=SM.n, ev=SM.ev, ts=SM.ts, form=SM.form, nosimt=NOSIMT, partial=True), open(SMP + 'sum.json', 'w'))\n"),
    ("out.close()\nprint('trk_live done", 
     "out.close()\n"
     "if SM is not None: SM.close(); json.dump(dict(n=SM.n, ev=SM.ev, ts=SM.ts, form=SM.form, nosimt=NOSIMT), open(SMP + 'sum.json', 'w')); print('N34', SM.n, 'nosimt', NOSIMT, flush=True)\n"
     "print('trk_live done"),
]
for a, b in rep:
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
open(dst, 'w').write(s); print('wrote', dst)

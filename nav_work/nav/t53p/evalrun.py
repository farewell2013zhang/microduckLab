"""t53p/evalrun.py (copy of t53d/evalrun.py + T53p). t53d/evalrun.py DET K NW NAME TAG [TAG ...]: run frozen detector DET (T47 | T53 | T53b) on the case chunks of TAGs; worker K of NW
(chunks split as i % 2 inside each module; NW=1 runs both halves). Output chunk pkls -> t53d/out/sets/NAME/DET/ (resumable).
Each DET runs in its own process (module names seg53/con53/eval53 exist in both t53c and t53d). t47/t53/t53c code is imported read-only."""
import sys, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t53p'
det, K, NW, name, tags = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:]
src = dict(T47=f'{N}/t53/e47', T53=f'{N}/t53c', T53b=D, T53n=f'{N}/t53c', T53p=D)[det]
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, src)
out = f'{D}/out/sets/{name}/{det}'; os.makedirs(out, exist_ok=True); os.makedirs(f'{D}/dev/{det}', exist_ok=True)
if det == 'T47':
    import eval47 as EV
    assert EV.__file__.startswith(src), EV.__file__
    EV.OUT = out; EV.D = f'{D}/dev/{det}'; EV.TAGS = tags
    for k in ([0, 1] if NW == 1 else [K]): EV.run(k)
else:
    import eval53 as EV
    assert EV.__file__.startswith(src), EV.__file__
    EV.OUT = out; EV.D = f'{D}/dev/{det}'
    if det == 'T53n':   # T53 frozen (t53c) with exactly one change: CEXT=0
        base = dict(EV.FROZEN53['PS3']); EV.SG.PS3['CEXT'] = 0; new = dict(EV.SG.PS3)
        diff = {k: (base.get(k), new.get(k)) for k in set(base) | set(new) if base.get(k) != new.get(k)}
        print('T53n config vs T53 (t53c seg53, FROZEN53):', 'PS3 T53 =', base, '| T53n =', new, '| differs only in', diff, flush=True)
        assert list(diff) == ['CEXT'] and 'OBJ' not in new and 'GROW' not in new
    if det == 'T53p':   # T53n + the T53p switches only (OWNE, ZPRUNE); everything else as t53c FROZEN53 with CEXT=0
        base = dict(CONTRA=1, TRIM=1, CSTOP=1, OWNX=1, CEXT=0, CEAR=(0.4, 2.5), CECI=0.2, CEN=4); new = dict(EV.SG.PS3)
        diff = {k: (base.get(k), new.get(k)) for k in set(base) | set(new) if base.get(k) != new.get(k)}
        print('T53p config vs T53n:', new, '| differs only in', diff, 'CP', EV.K.CP, flush=True)
        assert set(diff) == {'OWNE', 'ZPRUNE'}, diff
    for k in ([0, 1] if NW == 1 else [K]): EV.run(k, tags)

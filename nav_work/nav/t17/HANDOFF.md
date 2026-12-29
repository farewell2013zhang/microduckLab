# T17 handoff (2026-12-09) — design 055 §50: cut background locks while the target is NOT in view
## Code (Python only, flags default off; all off = t16/trust16 = c3: chk17 off 0 diffs t9f12_l_s42; FEAT17=1 0 diffs t9b_l_s37)
- trust17.py (trust16 subclass; when any T17 flag / FEAT17 is on, trust13d.Trust.pre is replaced by pre13d_17 = same code + logging + gates)
  CHW=c:ZC[:W] chain whole-region score before an ACQ chain is forced; MPC=m:R0:VR:TT[:OFF] memory relock position/time consistency;
  HSE=h:MS[:NK] stop-hold needs support (release after NK unmeasurable net frames / LLR < MS); CONF=k:NC[:HS] output confidence
  (low -> row/msg st 'observe', track False to follow.rs => nav searches; output only, after appearance learning).
- trk_r17.py (FEAT17 log out/TAG.f17_rp_SUF.jsonl; CONF -> st observe), trk_live17.py (CONF -> msg track False), bt17.sh/run_t17.sh (movers copied), m17.py.
- Analysis: a17.py (source attribution + simulated NC gate), a17b.py (lock-level AUC from rows), a17c.py (chain/mem/hold cue AUCs from f17 log),
  a17d.py (LORO logistic lock confidence, simulated output gate).

## Results (logs/m17_s2.txt, m17_s3.txt; c3 rerun = c3f with FEAT17 log, identical metrics to t16 c3)
| variant | vw | kept | AW/trk | AW lower / kept higher recs |
|---|---|---|---|---|
| c3f | 13.0 | 44.1 | 54.7 | - |
| chw275 CHW=c:2.75 | 12.8 | 43.6 | 54.5 | 5/12, 0/12 |
| mpc40 MPC=m:40:1:150:1 | 13.1 | 44.0 | 54.9 | 1/12, 1/12 |
| hse2 HSE=h:-99:2 | 12.3 | 42.2 | 52.5 | 12/12, 0/12 |
| hset HSE=h:-99:99:1 | 12.5 | 42.7 | 52.3 | 12/12, 0/12 |
| cmb chw275+hse2+mpc40 | 12.0 | 41.9 | 52.3 | 12/12, 0/12 |
| CONF NC>=1 / >=2 (simulated, output only, a17.py) | 12.5 / 10.8 | 41.8 / 35.0 | 50.6 / 41.0 | - |
Cue AUCs (a17b/a17c): chain Zc 0.64, mem distance-to-prediction 0.48 (wrong relocks sit where the target was), hold LLR 0.42;
LORO logistic lock confidence (a17d) = no better than counting strong frames.
Decision: nothing better on AW AND kept -> NO online run, not adopted, no Rust. Online ready: bt17.sh "106 108 109 110 111 112 113 114"
with XARM="CONF=k:2:1" (arms t17c = c3, t17x = c3 + XARM; TRUST_IMPL=py needed).
Draws: draw/wrong_types_off_c3f/inv_*, draw/wrong_types_off_cmb/inv_* (f3994: static dark box; memory copies a wrong trusted lock).
## Next
Trust decay (trusted / appearance-memory lock with no strong frame over N measurable net frames -> untrusted and not remembered);
memory only from locks with >= 2 strong frames; CONF needs an online test (user to decide on relaxing the offline rule).

# t61d HANDOFF (T61d, design 055 §110) started 2026-12-27
Code: pf61d.py (THE post-filter = t61c pf61c + SB local same-surface noise baseline for ST, CB change baseline, AP non-translating S3 ->
appeared-object rule, VS main objects never seen moving (lag 4/8 two-sided); rules in docstring), dsc61d.py / score61d.py (own detached
shadow class osh, draw61d panels), dsc_own.py, draw61d.py (title/legend outside image, 3x zoom of small wrong regions), video61d.py,
mktab61d.py, dev/devrun.sh, q61d.sh (final queue), probe1/probe2/diag_lost.py (diagnostics).
Dev (s280+s281 / dP / dY) C12_S3: r1 (2-sigma, mean/std) 3/6/28, 0/3/23, visits 4/6; r2 robust median/MAD 3/7/30, 0/4/23, 4/6;
r3 SBZ=1.5 3/7/30, 0/4/23, visits 5/6 (T61c m1: 4/14/32, 0/4/25, 5/6; NEW 0/6/21, 0/4/21, 0/6) -> FROZEN = r3;
r4 (+edges-very-clearly-lost path) dP seg 24 but S4 s217 8884 near-box blob back (19 false) -> not used.
AP / VS never fired on dev; on s282 (coordinator's examples) carpet objects 6254-8919 dropped by SB+CB, main obj 1 9964 by VS.
Final queue q61d.sh -> logs/Q61D.DONE | logs/Q61D.FAIL, log logs/q61d.log. After DONE: res/t61d.md + design §110 (backup
.bak_t61d_2026-12-27) + report (Chinese for the user).
Final queue DONE 2026-12-27 01:39; res/t61d.md and design §110 written. Nothing running.

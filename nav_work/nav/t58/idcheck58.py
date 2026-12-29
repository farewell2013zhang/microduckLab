"""t58/idcheck58.py: flags-off identity check. V1w re-run here (W flags off), scored on the OLD truth (logs/prb_probe_V1w_old.txt), must equal
the T57 V1w probe log (t57/logs/prb_probe_V1w.txt) line by line on every frame both contain (same scorer, same truth, same chunks)."""
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
a = {tuple(l.split()[:2]): l.strip() for l in open(f'{D}/t57/logs/prb_probe_V1w.txt') if l.strip()}
b = {tuple(l.split()[:2]): l.strip() for l in open(f'{D}/t58/logs/prb_probe_V1w_old.txt') if l.strip()}
com = sorted(set(a) & set(b)); diff = [k for k in com if a[k] != b[k]]
msg = f'idcheck: common frames {len(com)} (t57 {len(a)}, t58 {len(b)}), differing {len(diff)}' + (f' first {[(a[k], b[k]) for k in diff[:3]]}' if diff else ' -> V1w re-run bit-identical in the scored output')
print(msg); open(f'{D}/t58/res/idcheck.txt', 'w').write(msg + '\n')
raise SystemExit(1 if diff or not com else 0)

"""t39/select39.py: T39 selection rule on the OLD 12 (see qB39.sh header) -> t39/res/select.txt."""
import json
J = json.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t39/res/eval39_old.json'))
C = [(k.split('|')[1], v['diff']) for k, v in J.items() if k.startswith('c3c|td')]
ok = [c for c in C if c[1]['fk'][0] >= -6.0]
best = min(ok, key=lambda c: c[1]['aw'][0]) if ok else max(C, key=lambda c: c[1]['fk'][0])
nm = best[0]; spec = nm[2:4] + ':' + nm[4:]
open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t39/res/select.txt', 'w').write(f'{nm} {spec} fk {best[1]["fk"][0]:+.2f} aw {best[1]["aw"][0]:+.2f} qualified {len(ok)}/{len(C)}\n')
print('select', nm, spec)

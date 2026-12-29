"""dev helper: stats of decided cases. dbg.py NAME CLS VERDICT [W] [MAX]"""
import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t45c'); import sum45c as S
nm, cls, v = sys.argv[1:4]; W = sys.argv[4] if len(sys.argv) > 4 else 'G5'; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 15
S.SFX = '.' + nm; R = [r for r in S.load() if r['tag'] in S.GROUPS['tuning']]
for r in [r for r in R if r['cls'] == cls and r['dec'][W] == v][:mx]:
    st = r['st'][W]; print(r['tag'][-4:], r['ci'], round(r['depth'] or -1, 2), r['zkind'], {k: st.get(k) for k in ('J', 'At', 'Az', 'zt', 'zz', 'se', 'rho', 'srho', 'a', 'res', 'ep', 'Pn', 'ch', 'why')})

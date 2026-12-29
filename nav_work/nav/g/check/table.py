import re,glob
rows={}
for c in ['gt','gf']:
  for s in range(8,14):
    t=open(f'{c}_s{s}L3.log').read()
    g=lambda p: re.search(p,t)
    cov=float(g(r'coverage of reachable floor ([\d.]+)%').group(1))
    m=g(r'obstacle cells (\d+): within 5 cm ([\d.]+)%, true wall edge covered ([\d.]+)%, clusters<=3 (\d+) \((\d+) false\)')
    n=g(r'node error after fit mean ([\d.]+) max ([\d.]+)')
    p=g(r'penalised collision events (\d+)')
    dur=g(r'jsonl: (\d+) s, walked ([\d.]+) m, goals (\d+)')
    un=g(r'frontiers left unreachable at the end (\d+)')
    oh=g(r'under overhang.*events (\d+)')
    mv=g(r'contact events (\d+)')
    rows[(c,s)]=[cov,int(m.group(1)),float(m.group(2)),float(m.group(3)),int(m.group(5)),int(m.group(4)),float(n.group(1)),float(n.group(2)),int(p.group(1)),int(dur.group(1)),float(dur.group(2)),int(un.group(1)),int(oh.group(1)),int(mv.group(1))]
hdr='cov obs in5 wall false cl3 nmean nmax pen dur walk unr ovh mov'.split()
print('cfg seed '+' '.join(f'{h:>6}' for h in hdr))
import numpy as np
for c in ['gt','gf']:
  for s in range(8,14): print(c,s,' '.join(f'{v:6}' for v in rows[(c,s)]))
  a=np.array([rows[(c,s)] for s in range(8,14)],float); print(c,'mean',' '.join(f'{v:6.1f}' for v in a.mean(0)))
print('diff gf-gt')
d=np.array([[rows[('gf',s)][i]-rows[('gt',s)][i] for i in range(len(hdr))] for s in range(8,14)])
for s,r in zip(range(8,14),d): print(s,' '.join(f'{v:6.1f}' for v in r))
print('mean',' '.join(f'{v:6.1f}' for v in d.mean(0)))
print('sd  ',' '.join(f'{v:6.1f}' for v in d.std(0,ddof=1)))

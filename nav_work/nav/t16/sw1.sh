#!/bin/zsh
# T14 sweep 1: c3 baseline with feature log (behaviour = c3), then flag-off identity check vs t13d c3
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t16
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
FEAT=1 ./rp14.sh c3 "$C3"
for T in t9b_l_s37 t9f12_l_s42; do
  python3 - $T <<'P'
import sys, json
t=sys.argv[1]
A=[json.loads(l) for l in open(f'out/{t}.trk_rp_c3.jsonl')]; B=[json.loads(l) for l in open(f'../t13d/out/{t}.trk_rp_c3.jsonl')]
k=lambda q:(q['st'],None if q['u'] is None else round(q['u'],6),None if q['v'] is None else round(q['v'],6),q['bb'],q['path'],q['misses'],q['still'])
d=[i for i,(a,b) in enumerate(zip(A,B)) if k(a)!=k(b)]; print('IDENT',t,len(A),len(B),'diff',len(d),d[:3])
P
done
echo SW1 DONE

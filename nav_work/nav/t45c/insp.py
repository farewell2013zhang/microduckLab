"""dev helper: per-class verdict shares on tuning seeds for out/*.g45c.NAME.jsonl (prints only)"""
import sys, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t45c'); import sum45c as S
for nm in sys.argv[1:]:
    S.SFX = '.' + nm; R = [r for r in S.load() if r['tag'] in S.GROUPS['tuning']]
    print('==', nm)
    for cls in ('synT', 'fixTm', 'fixFunk', 'synS'):
        sub = [r for r in R if r['cls'] == cls]
        for W in ('G5', 'G10'):
            c = collections.Counter(r['comb'][W] for r in sub); l = collections.Counter(r['dec'][W] for r in sub); t = sum(r['tile'][W] == 'ok' for r in sub)
            why = collections.Counter(r.get('st', {}).get(W, {}).get('why') for r in sub if r['dec'][W] == 'unk')
            n = max(len(sub), 1)
            print(f"{cls:8s} {W} n={len(sub)} COMB ok {100*c['ok']/n:.0f} rej {100*c['rej']/n:.0f} | LOOK ok {100*l['ok']/n:.0f} rej {100*l['rej']/n:.0f} unk {l['unk']} none {l['none']} | TILE {100*t/n:.0f} | why {dict(why)}")
    Sn = [r for r in R if r['cls'] == 'synS' and r['depth'] is not None and r['depth'] < 0.6]
    print('synS<0.6', len(Sn), 'COMB G5 ok', sum(r['comb']['G5'] == 'ok' for r in Sn), 'rej', sum(r['comb']['G5'] == 'rej' for r in Sn))
    for W in ('D5', 'D10'):
        d = S.dstats(R, W); print(W, f"recall {d['rec']:.0f} ({d['found']}/{d['nt']}) fpw {d['fpw']:.2f} near {d['near']:.2f}")

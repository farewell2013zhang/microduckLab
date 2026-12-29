"""t13b/sum_pr.py NET [NET ...] -- TAGS: pooled table of eval_pr results (same frames for every net)."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
from eval_pr import ap
a = sys.argv[1:]; k = a.index('--'); nets, tags = a[:k], a[k + 1:]
print('net | mov rec | det>=10% | pix prec(mov) | false blobs/frame | frames w/ false blob | still det | AP | rec@FP1% | per-rec det')
for n in nets:
    R = [json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c/res/pr_{n}_{t}.json')) for t in tags]
    mv = [x for r in R for x in r['moving']]; al = [x for r in R for x in r['moving'] + r['still'] + r['none']]; stl = [x for r in R for x in r['still']]
    rec = np.array([x[1] for x in mv]); hp = sum(np.array(r['hp']) for r in R); hn = sum(np.array(r['hn']) for r in R)
    per = [round(100 * np.mean([x[1] >= 0.1 for x in r['moving']])) for r in R]
    print(f"{n} | {rec.mean():.3f} | {100 * (rec >= 0.1).mean():.1f} | {np.mean([x[2] for x in mv if x[2] is not None]):.3f} | "
          f"{np.mean([x[4] for x in al]):.2f} | {100 * np.mean([x[4] > 0 for x in al]):.1f} | {100 * np.mean([(x[1] or 0) >= 0.1 for x in stl]):.1f} | "
          "%.3f | %.3f | " % ap(hp, hn) + ' '.join(map(str, per)))

"""t5b/table5b.py LOG.txt ...: compact per-run row (design 055 T5b): in view window % and s, in follow goals % and s,
blocked share of the follow-goal budget, losses > 10 s (in follow goals), re-see med/p90, give-ups, penalised
collisions, falls (score_run 'fell' / 'fall' lines), node error mean/max, coverage, viewpoints set, walked."""
import sys, re
def g(p, s, k=1, d="-"):
    m = re.search(p, s)
    return m.group(k) if m else d
print("| run | in view window (s) | in follow goals (s) | blocked | beyond reach | est. wrong | loss>10 s (follow) | re-see med/p90 s | give-ups | pen. coll. | falls | node err mean/max cm | coverage | vps / walked m |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in sys.argv[1:]:
    s = open(f).read()
    tag = g(r"== (\S+): window", s)
    T = float(g(r"window ([0-9.]+) s from", s, d="nan"))
    iv = float(g(r"in view ([0-9.]+)%  locked", s, d="nan"))
    ivf = float(g(r"in view in follow goals ([0-9.na]+)%", s, d="nan"))
    tf = float(g(r"in view in follow goals [0-9.na]+% \(([0-9.]+) s\)", s, d="nan"))
    fall = len(re.findall(r"FALLEN", s))
    print(f"| {tag} | {iv:.1f}% ({iv * T / 100:.0f}) | {ivf:.1f}% ({ivf * tf / 100:.0f} of {tf:.0f}) | {g(r'blocked/far ([0-9.]+%)', s)} | {g(r'beyond reach ([0-9.]+%)', s)} | {g(r'aim wrong .estimate. ([0-9.]+%)', s)} | "
          f"{g(r'>10 s: ([0-9]+)', s)} ({g(r'losses > 10 s inside follow goals ([0-9]+)', s)}) | {g(r're-see median ([0-9.na]+) s', s)}/{g(r're-see median [0-9.na]+ s p90 ([0-9.na]+) s', s)} | "
          f"{g(r'give-ups ([0-9]+)', s)} | {g(r'penalised collision events ([0-9]+)', s)} | {fall} | {g(r'node error after fit mean ([0-9.]+)', s)}/{g(r'node error after fit mean [0-9.]+ max ([0-9.]+)', s)} | "
          f"{g(r'coverage of reachable floor ([0-9.]+%)', s)} | {g(r'viewpoints set ([0-9]+)', s)} / {g(r'walked ([0-9.]+) m, ToF', s)} |")

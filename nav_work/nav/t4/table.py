"""t4/table.py LOG.txt ...: one row per run log (t3/t4 run scripts) - in view (window / follow goals / walking /
retreating), losses > 10 s (closed), re-see median, penalised collisions, collision events while walking/retreating,
give-way waits/detours/throughs and losses after them, hold releases, node error mean/max, coverage."""
import sys, re
def g(p, s, k=1, d="-"):
    m = re.search(p, s)
    return m.group(k) if m else d
print("| run | in view | in follow goals | walking | retreat (n) | loss>10 s | re-see med | pen. coll. | coll. walking | give-way w/d/t | loss>10 after give-way | hold rel | node err mean/max cm | coverage |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in sys.argv[1:]:
    s = open(f).read()
    tag = g(r"== (\S+): window", s)
    ev = g(r"collision events with act (\[.*\])", s, d="[]")
    gw = g(r"pass-throughs\] (\S+, \S+, \S+\]|None)", s)
    walk_hits = len(re.findall(r"'(Walk|Retreat)'", ev))
    print(f"| {tag} | {g(r'in view ([0-9.]+%)  locked', s)} | {g(r'in follow goals ([0-9.na]+%)', s)} | {g(r'walking ([0-9.na]+%)', s)} | "
          f"{g(r'retreating ([0-9.na]+%)', s)} ({g(r'([0-9]+) retreats', s)}) | {g(r'>10 s: ([0-9]+)', s)} | {g(r're-see median ([0-9.]+) s', s)} | "
          f"{g(r'penalised collision events ([0-9]+)', s)} | {walk_hits} | {gw} | {g(r'of a give-way ([0-9]+)', s)} | "
          f"{g(r'hold releases ([0-9]+)', s)} | {g(r'node error after fit mean ([0-9.]+)', s)}/{g(r'node error after fit mean [0-9.]+ max ([0-9.]+)', s)} | {g(r'coverage of reachable floor ([0-9.]+%)', s)} |")

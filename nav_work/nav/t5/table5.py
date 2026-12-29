"""t5/table5.py LOG.txt ...: one row per run log (t4 / t5 run scripts): in view (window / follow goals), losses > 10 s
(all / inside follow goals for T5 logs), re-see median / p90, give-ups, vetoes, false re-locks inside bans, penalised
collisions, node error mean/max, coverage."""
import sys, re
def g(p, s, k=1, d="-"):
    m = re.search(p, s)
    return m.group(k) if m else d
print("| run | in view | in follow goals | loss>10 s (in follow) | re-see med / p90 s | give-ups | acq | vetoes | false re-locks | search eps / regions / ToF cues | pen. coll. | node err mean/max cm | coverage | budget: blocked / beyond reach / est. wrong / lag / empty hold | in view of reachable | P(keep 1 s) | re-see no give-way med/p90 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in sys.argv[1:]:
    s = open(f).read()
    tag = g(r"== (\S+): window", s)
    vet = g(r"vetoes \(1 m / 1 min\) ([0-9]+)", s)
    print(f"| {tag} | {g(r'in view ([0-9.]+%)  locked', s)} | {g(r'in follow goals ([0-9.na]+%)', s)} | {g(r'>10 s: ([0-9]+)', s)} ({g(r'losses > 10 s inside follow goals ([0-9]+)', s)}) | "
          f"{g(r're-see median ([0-9.na]+) s', s)} / {g(r're-see median [0-9.na]+ s p90 ([0-9.na]+) s', s)} | {g(r'give-ups ([0-9]+)', s)} | {g(r'acquisitions ([0-9]+)', s)} | "
          f"{vet} | {g(r'FALSE RE-LOCKS inside a ban ([0-9]+)', s)} | "
          f"{g(r'search episodes ([0-9None]+)', s)} / {g(r'hidden regions walked to ([0-9None]+)', s)} / {g(r'ToF cues ([0-9None]+)', s)} | "
          f"{g(r'penalised collision events ([0-9]+)', s)} | {g(r'node error after fit mean ([0-9.]+)', s)}/{g(r'node error after fit mean [0-9.]+ max ([0-9.]+)', s)} | {g(r'coverage of reachable floor ([0-9.]+%)', s)} | "
          f"{g(r'blocked/far ([0-9.]+%)', s)} / {g(r'beyond reach ([0-9.]+%)', s)} / {g(r'aim wrong .estimate. ([0-9.]+%)', s)} / {g(r'head/body lag ([0-9.]+%)', s)} / {g(r'hold on empty spot ([0-9.]+%)', s)} | "
          f"{g(r'unblocked-and-reachable time ([0-9.]+%)', s)} | {g(r'moving.? ([0-9.]+%)', s)} | {g(r'give-way losses median ([0-9.na]+) s', s)}/{g(r'give-way losses median [0-9.na]+ s p90 ([0-9.na]+)', s)} |")

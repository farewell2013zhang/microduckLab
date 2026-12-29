import sys, scenes_fix2, toy_fix2 as toy
names = sys.argv[1:]
pr = dict(eps_out=0.05, pi_else=1e-3, b_scale=1.0, lookalike_pseudo=0.5)
for n in names:
    r = toy.run(n, pr, verbose=False)
    print(f'RESULT {n}: non-target claims {r["other_claims"]}, max P(non-target) {r["worst_other"]:.2e}, target claimed {r["target_claim"]}/{r["target_visible"]}', flush=True)

import sys, scenes_fix, toy_fix as toy
toy.DEBUG=True
pr = dict(eps_out=0.05, pi_else=1e-3, b_scale=1.0, lookalike_pseudo=0.5)
toy.run(sys.argv[1], pr, verbose=True)

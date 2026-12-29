# share of time in-place turning and turn-direction flips per minute, by follow lock state
import sys, json, numpy as np
for s in (106,108,109,110,111,112,113,114):
    out = []
    for a in 'cx':
        R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/t18{a}_l_s{s}.jsonl') if '"d_odom"' in l[:20000]]
        R = [d for d in R if d.get('sim_t') and d.get('follow')]
        t = np.array([d['sim_t'] for d in R]); dt = np.clip(np.diff(t, append=t[-1]), 0, 0.5)
        turn = np.array([abs(d['vyaw']) > 0.5 and abs(d['vx']) < 0.05 for d in R]); sg = np.sign([d['vyaw'] for d in R])
        lk = np.array([bool(d['follow'].get('locked')) for d in R])
        fl = 0; prev = 0
        for i in range(len(R)):
            if turn[i]:
                if prev and sg[i] != prev: fl += 1
                prev = sg[i]
        T = dt.sum()
        out.append(f"{a}: turn {100*dt[turn].sum()/T:4.1f}% (locked {100*dt[turn&lk].sum()/max(dt[lk].sum(),1):4.1f}%, unlocked {100*dt[turn&~lk].sum()/max(dt[~lk].sum(),1):4.1f}%) flips/min {60*fl/T:4.1f}")
    print(s, ' | '.join(out))

"""Check TargetLayer.joint against the exact posterior, case by case (worked out by hand below).

Identities: 't' the target (always exists), 'k' a known other that exists with probability q (its
absent mass is 1 - q at creation). h_e: hidden mass after this frame's observation, in the same units
as the explaining masses m. Tracks: new births b (entries m_e, anonymous e_a) and existing rows
carried from last frame (marginals).

Case 1, one birth, no existing rows:
  P(b=t) = m_t (absent_k + h_k) / [ m_t (absent_k + h_k) + m_k h_t + e_a h_t (absent_k + h_k) ]
Case 2, one existing row x with P(x=t)=p, P(x=a)=1-p, target hidden mass h_t (prior 1-p before
this frame's look, F_t), one birth b, no known identity:
  worlds: x=t,b=a: p * e_a ; x=a,b=t: m_t ; x=a,b=a: e_a * h_t     (m_t, h_t already include 1-p)
  P(b=t) = m_t / (p e_a + m_t + e_a h_t)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import target_layer_v5 as T


class FakeHidden:
    def __init__(self, total, absent=0.0):
        self._t, self.absent = total, absent

    def total(self):
        return self._t

    def scale(self, f):
        self._t *= f


def layer(hidden_t, known=None):
    tl = T.TargetLayer.__new__(T.TargetLayer)
    tl.hidden = FakeHidden(hidden_t)
    tl.known = {}
    if known:
        tl.known[9] = (FakeHidden(known[0], known[1]), 'green')
    tl.W, tl.T, tl.W_prior = {}, {}, {}
    return tl


def case1():
    m_t, m_k, e_a, h_t, h_k, absent = 0.3, 2e-5, 1e-4, 0.4, 2.7e-5, 1 - 3e-5
    tl = layer(h_t, (h_k, absent))
    tl.W['b'] = {'t': m_t, ('k', 9): m_k, 'a': e_a}
    tl.joint(births=['b'], free={'t': 1.0, ('k', 9): 3e-5})
    exact = m_t * (absent + h_k) / (m_t * (absent + h_k) + m_k * h_t + e_a * h_t * (absent + h_k))
    return tl.W['b'].get('t', 0), exact


def case2():
    p, e_a, m_t, h_t = 0.6, 1e-3, 0.2, 0.25  # m_t, h_t in units that include the prior 1 - p
    tl = layer(h_t)
    tl.W['x'] = {'t': p, 'a': 1 - p}
    tl.W_prior = {'x': {'t': p, 'a': 1 - p}}
    tl.W['b'] = {'t': m_t, 'a': e_a}
    tl.joint(births=['b'], free={'t': 1 - p})
    exact = m_t / (p * e_a + m_t + e_a * h_t)
    return tl.W['b'].get('t', 0), exact


if __name__ == '__main__':
    for name, fn in [('case 1', case1), ('case 2', case2)]:
        got, exact = fn()
        print(f'{name}: joint {got:.9f}  exact {exact:.9f}  {"OK" if abs(got - exact) < 1e-9 else "MISMATCH"}')

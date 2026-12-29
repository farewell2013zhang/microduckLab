"""t39/turndef39.py: design 055 T39 turn-aware acquisition (T37 direction 1). TURNDEF=HI:LO (deg/s).
A lock born (new lock id: own net birth, ACQ chain force or SHOLD memory relock alike) while the camera turns >= HI deg/s is
not reported (row st 'defer', live track False) until the first frame whose turn rate is < LO deg/s; from then on it is reported
as usual. Existing / already reported locks are untouched; the tracker's internal state is unchanged (output layer only).
Turn rate = angle of the sensors' camera step (REALSTEP real offline, the live sensors' step online) / sim time between frames;
on a gap frame the last rate is kept."""
import numpy as np


class TurnDefer:
    def __init__(self, spec):
        self.hi, self.lo = (float(x) for x in spec.split(':'))
        self.pend = None; self.last_id = None; self.prev_t = None; self.w = 0.0
        self.n_def = 0; self.n_births = 0; self.n_deferred = 0

    def rate(self, rel, sim_t, gap):
        if not gap and rel is not None and self.prev_t is not None and sim_t > self.prev_t:
            a = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
            self.w = a / (sim_t - self.prev_t)
        self.prev_t = sim_t
        return self.w

    def ok(self, track, lock_id):
        """True = report this frame's lock; False = hide it (deferred)."""
        if not track:
            self.pend = None; self.last_id = None
            return False
        if lock_id != self.last_id:
            self.n_births += 1
            if self.w >= self.hi:
                self.pend = lock_id; self.n_deferred += 1
        self.last_id = lock_id
        if self.pend == lock_id:
            if self.w < self.lo:
                self.pend = None
                return True
            self.n_def += 1
            return False
        return True

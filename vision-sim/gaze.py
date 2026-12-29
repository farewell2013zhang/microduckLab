"""Hold still to see, as a pigeon does: motion is only trusted while the head is settled."""

from __future__ import annotations

from enum import Enum

import numpy as np


class Phase(Enum):
    MOVE = "move"
    SETTLE = "settle"
    OBSERVE = "observe"
    TRACK = "track"
    VERIFY = "verify"


class GazeScheduler:
    """Search in fixations, and interrupt a track now and then with a short look at the target."""

    def __init__(
        self,
        fps: float,
        yaw_points: tuple[float, ...] = (0.0, 0.45, -0.45, 0.9, -0.9),
        pitch_points: tuple[float, ...] = (0.0, 0.2),
        settle_s: float = 0.2,
        observe_s: float = 0.8,
        stay_longest_s: float = 1.5,
        verify_every_s: float = 2.0,
        verify_s: float = 0.2,
        recover_s: float = 1.0,
    ):
        self.view = [(p, y) for p in pitch_points for y in yaw_points]
        self.settle = max(1, round(settle_s * fps))
        self.observe = max(1, round(observe_s * fps))
        self.stay_longest = max(1, round(stay_longest_s * fps))
        self.stayed = 0
        self.verify_every = max(1, round(verify_every_s * fps))
        self.verify = max(1, round(verify_s * fps))
        self.recover = max(1, round(recover_s * fps))
        self.anchor: np.ndarray | None = None
        self.phase = Phase.SETTLE
        self.left = self.settle
        self.index = 0
        self.tracked_for = 0

    @property
    def offset(self) -> np.ndarray:
        """Pitch and yaw from the head's home, for the search."""
        return np.array(self.view[self.index]) if self.anchor is None else self.anchor

    def lost(self, offset: np.ndarray) -> None:
        """The target went: it is most likely still near here, so look here before anywhere else."""
        self.anchor = np.array(offset, dtype=float)
        self.phase, self.left = Phase.OBSERVE, self.recover

    @property
    def detect(self) -> bool:
        """New targets are believed only in a fixation."""
        return self.phase is Phase.OBSERVE

    @property
    def hold_head(self) -> bool:
        return self.phase is not Phase.TRACK

    def step(self, target_locked: bool, head_settled: bool, interesting: bool = False) -> Phase:
        """`interesting`: something may be moving here, so do not look away just yet."""
        if target_locked:
            return self._step_tracking()
        if self.phase in (Phase.TRACK, Phase.VERIFY):
            self.phase, self.left = Phase.OBSERVE, self.observe
            return self.phase
        if self.phase is Phase.MOVE:
            if head_settled:
                self.phase, self.left = Phase.SETTLE, self.settle
            return self.phase
        if self.phase is Phase.OBSERVE and interesting and self.stayed < self.stay_longest:
            self.stayed += 1
            return self.phase
        self.left -= 1
        if self.left > 0:
            return self.phase
        self.stayed = 0
        if self.phase is Phase.SETTLE:
            self.phase, self.left = Phase.OBSERVE, self.observe
        elif self.anchor is not None:
            # Carry the search on from where it was lost, not from wherever it last stopped.
            self.index = int(np.argmin([np.hypot(*(np.array(v) - self.anchor)) for v in self.view]))
            self.anchor = None
            self.phase = Phase.MOVE
        else:
            self.index = (self.index + 1) % len(self.view)
            self.phase = Phase.MOVE
        return self.phase

    def _step_tracking(self) -> Phase:
        if self.phase is Phase.VERIFY:
            self.left -= 1
            if self.left <= 0:
                self.phase, self.tracked_for = Phase.TRACK, 0
            return self.phase
        self.phase = Phase.TRACK
        self.tracked_for += 1
        if self.tracked_for >= self.verify_every:
            self.phase, self.left = Phase.VERIFY, self.verify
        return self.phase

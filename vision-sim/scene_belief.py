"""What is this moving region? Four explanations, each clue moves the odds, none decides alone.

Evidence is in log-odds and leaks back towards the prior, so that one bad frame is forgotten and
only what keeps being true adds up. Numbers on the object column follow the clue audit; the rest wait for labelled regions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KINDS = ("object", "shadow", "reflection", "residual")
PRIOR = np.log(np.array([0.55, 0.15, 0.15, 0.15]))

# clue, observed value -> how much each kind expects it (object, shadow, reflection, residual)
CLUES: dict[tuple[str, bool], tuple[float, float, float, float]] = {
    ("reading_on_floor", True): (-0.2, 0.5, 0.5, 0.2),
    ("reading_on_floor", False): (0.9, -1.2, -1.2, 0.0),
    ("lines_run_through", True): (-0.3, 0.3, 0.9, 0.4),
    ("lines_run_through", False): (0.4, -0.2, -0.5, -0.1),
    ("camera_explains_it", True): (-0.5, -0.3, -0.3, 1.0),
    ("camera_explains_it", False): (0.3, 0.2, 0.2, -1.0),
    ("darker_copy_of_surroundings", True): (-0.3, 1.1, 0.0, 0.0),
    ("darker_copy_of_surroundings", False): (0.3, -0.8, 0.0, 0.0),
    ("something_above_moves_with_it", True): (-0.4, 0.8, 0.8, 0.0),
    ("something_below_moves_with_it", True): (0.6, -0.3, -0.3, 0.0),
    ("appearance_tracker_agrees", True): (0.3, 0.1, 0.1, -0.3),
    ("appearance_tracker_agrees", False): (-1.5, 0.0, 0.0, 0.8),
    ("floor_contact_matches_range", True): (0.2, 0.3, -0.6, 0.0),
    ("floor_contact_matches_range", False): (0.0, -0.3, 0.4, 0.0),
    ("nothing_moves_here", True): (-0.4, -0.2, -0.2, 0.8),
    ("network_sees_something_real", True): (0.6, -0.3, -0.4, -0.4),
    ("network_sees_something_real", False): (-0.3, 0.1, 0.1, 0.3),
    ("real_size_steady", True): (0.2, 0.0, -0.2, -0.3),
    ("real_size_steady", False): (-0.15, 0.0, 0.1, 0.2),
}


def learned_clues(path: Path = Path(__file__).parent / "clue_weights.json") -> dict:
    """The measured weights where a clue has been audited, the guesses above otherwise."""
    clues = dict(CLUES)
    if path.exists():
        for key, change in json.load(path.open()).items():
            name, value = key.split("|")
            clues[(name, value == "True")] = tuple(change)
    return clues


LEARNED = learned_clues()


class SceneBelief:
    def __init__(self, leak: float = 0.04):
        self.leak = leak
        self.evidence = np.zeros(4)
        self.frames = 0
        self.heard: list[tuple[str, bool]] = []  # this frame's clues, for auditing

    def reset(self) -> None:
        self.evidence[:] = 0.0
        self.frames = 0

    def step(self) -> None:
        """Once a frame, before the clues."""
        self.evidence *= 1.0 - self.leak
        self.frames += 1

    def new_frame(self) -> None:
        """Start the audit record; call before anything looks at this frame."""
        self.heard = []

    def observe(self, clue: str, value: bool, strength: float = 1.0) -> None:
        change = LEARNED.get((clue, bool(value)))
        self.heard.append((clue, bool(value)))
        if change is not None:
            self.evidence += strength * np.array(change)

    @property
    def odds(self) -> np.ndarray:
        scores = PRIOR + self.evidence
        scores -= scores.max()
        p = np.exp(scores)
        return p / p.sum()

    @property
    def object_probability(self) -> float:
        return float(self.odds[0])

    @property
    def likeliest(self) -> str:
        return KINDS[int(np.argmax(self.odds))]

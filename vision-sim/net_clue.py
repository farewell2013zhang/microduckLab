"""The small motion network as one more clue: where it thinks something really moves."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from tracker import homography
from train_motion import MotionNet

FRAMES = 4
SIZE = (90, 160)  # (width, height): upright frames, quartered


class NetClue:
    def __init__(self, K: np.ndarray, path: str = "models/motion_v2/best.pt"):
        saved = torch.load(Path(__file__).parent / path, weights_only=False)
        self.net = MotionNet(width=saved["width"])
        self.net.load_state_dict(saved["state"])
        self.net.eval()
        self.K = K
        self.frames: list[np.ndarray] = []
        self.steps: list[np.ndarray] = []

    def update(self, rgb: np.ndarray, R_step: np.ndarray) -> np.ndarray | None:
        """Full-size map of 0..1, once enough frames have been seen."""
        h, w = rgb.shape[:2]
        self.frames = (self.frames + [rgb])[-FRAMES:]
        self.steps = (self.steps + [R_step])[-FRAMES:]
        if len(self.frames) < FRAMES:
            return None
        grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in self.frames]
        aligned = [cv2.resize(grey[-1], SIZE, interpolation=cv2.INTER_AREA)]
        H = np.eye(3)
        for back in range(1, FRAMES):
            H = H @ homography(self.K, self.steps[-back])
            aligned.insert(0, cv2.resize(cv2.warpPerspective(grey[-1 - back], H, (w, h)), SIZE, interpolation=cv2.INTER_AREA))
        stack = np.dstack([*aligned, cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)])
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy(stack).permute(2, 0, 1)[None].float() / 255))[0, 0].numpy()
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)

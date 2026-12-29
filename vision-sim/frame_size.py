"""The robot's camera image size, in one place (036). The head camera is mounted a quarter turn off; the robot's video
service turns the stream upright (mediad --rotate 90), so every algorithm sees an UPRIGHT 360 wide x 640 tall image."""
import os as _os

SCALE = float(_os.environ.get("VS_SCALE", "1"))  # (user, 2026-11-16, speed for the robot) a lower resolution: 0.5 -> 180 x 320
WIDTH, HEIGHT = int(round(360 * SCALE)), int(round(640 * SCALE))

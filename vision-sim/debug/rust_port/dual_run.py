"""dual_run.py kind world:seed -> the run recorded as run_job.sh records it (env from the caller), with DualTracker."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import dual_tracker  # noqa: E402,F401  (patches net_tracker.NetTracker)

kind, run = sys.argv[1], sys.argv[2]
if kind == "real":
    sys.argv = ["realistic_worlds.py", "record", run]
    runpy.run_path(str(ROOT / "realistic_worlds.py"), run_name="__main__")
else:
    sys.argv = ["record_runs.py", run]
    runpy.run_path(str(ROOT / "debug/design_029/record_runs.py"), run_name="__main__")

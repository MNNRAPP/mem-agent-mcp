import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

prior = os.environ.get("PYTHONPATH", "")
os.environ["PYTHONPATH"] = str(ROOT) + (os.pathsep + prior if prior else "")

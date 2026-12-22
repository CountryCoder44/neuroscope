import sys
from pathlib import Path

# Makes monitor_fakes importable under pytest's importlib mode.
sys.path.insert(0, str(Path(__file__).parent))

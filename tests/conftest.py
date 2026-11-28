"""Keep upstream imports from loading any user configuration during tests."""

import os
from pathlib import Path

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(Path(__file__).resolve().parents[1])
os.environ["MSWEA_SILENT_STARTUP"] = "1"

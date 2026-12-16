# Build portable filesystem paths.
from pathlib import Path
# Locate project files independently of the working directory.
ROOT = Path(__file__).resolve().parents[1]
# Store reusable weights here.
MODELS = ROOT / "models"
# Separate inputs from model files.
DATA = ROOT / "data"
# Keep training ZIPs together.
ARCHIVES = DATA / "archives"
# Write evaluation summaries outside the inputs.
REPORTS = ROOT / "reports"

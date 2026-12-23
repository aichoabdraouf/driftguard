"""All paths are relative to the project root (the folder that contains src/).
Nothing here needs editing when the project is moved or downloaded again."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
GROUND_TRUTH = DATA / "ground_truth"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
PS1 = Path(__file__).resolve().parent / "collect_state.ps1"

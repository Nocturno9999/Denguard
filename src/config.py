"""Shared settings. Every notebook and script imports from here.
Do NOT change these values without telling the leader (changing them breaks fair comparison)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Dengue Fever Hematological Dataset.csv"
CLEAN_PATH = ROOT / "data" / "dengue_clean.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

TARGET = "Result"          # 'positive' / 'negative'
POSITIVE_LABEL = "positive"
SEED = 42                  # one seed for the whole project
TEST_SIZE = 0.20
CV_FOLDS = 5

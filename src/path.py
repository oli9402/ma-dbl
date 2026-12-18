"""
Central project paths.

in files use: 

- from src.path import DATA_CASE_STUDY
- df = pd.read_csv(DATA_CASE_STUDY / "raw.csv")

"""

from pathlib import Path

# Repo root: src/path.py -> parents[1]
ROOT = Path(__file__).resolve().parents[1]

# Data
DATA_DIR = ROOT / "data"
DATA_SIMULATION = DATA_DIR / "01-Simulation"
DATA_CASE_STUDY = DATA_DIR / "02-Case Study"

# Results
RESULTS_DIR = ROOT / "results"
RESULTS_EXPERIMENTS = RESULTS_DIR / "experiments"
RESULTS_DIAGNOSTICS = RESULTS_DIR / "diagnostics"
RESULTS_EDA = RESULTS_DIR / "eda"

# Thesis
THESIS_DIR = ROOT / "MasterThesis_DML"
THESIS_TABLES = THESIS_DIR / "tables"

# Other
RESSOURCES_DIR = ROOT / "ressources"
CONFIG_DIR = ROOT / "config"
NOTEBOOKS_DIR = ROOT / "notebooks"

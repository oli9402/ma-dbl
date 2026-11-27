"""
Replication of Nachtigall et al 2024 and extension to DML framework PLPR (Clarke & Posali 2024)

Model
- TWFE
- PLPR

run from root: 
    python -m src.case_study.models.twfe_model
"""


import numpy as np, pandas as pd
import pyfixest as pf
from pyfixest.estimation import Feols
from src.path import DATA_CASE_STUDY
from sklearn.preprocessing import StandardScaler  


PANEL_FILE = DATA_CASE_STUDY / "nachtigall_panel.csv"

TREATMENT = "capmf_lag"   # lagged CAPMF
CONTROLS = ["log_gdp", "log_gdp_sq", "hp_cycle", "log_pop", "imports", "services", "rule_of_law"]
OUTCOME = "log_ghg"

def load_panel() -> pd.DataFrame:
    return pd.read_csv(PANEL_FILE)


def twfe_model(panel: pd.DataFrame) -> Feols:
    """
    Standaridise treatment as in Nachtigall
    TWFE: country and year fixed effects, SEs clustered by country and year
    """
    formula = f"{OUTCOME} ~ {TREATMENT} + {' + '.join(CONTROLS)} | ISO + year"
    fit = pf.feols(formula, data=panel, vcov={"CRV1": "ISO + year"})
    return fit






def main():
    panel = load_panel()
    fit = twfe_model(panel)
    fit.summary()
    print(f"\nN = {fit._N}   (Nachtigall et al. 2024, Table 3 col. 1: -0.120 (0.034), N = 993)")
    print(f"theta = {fit.coef()[TREATMENT]:.3f}   SE = {fit.se()[TREATMENT]:.3f}")


if __name__ == "__main__":
    main()

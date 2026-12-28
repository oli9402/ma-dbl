"""
Loading and diagnostics of the ACIC 2019 data (high- and low-dimensional setting).

    acic_files(setting, dgp)   the 100 datasets of one DGP with their true ATE
    load_acic(setting, file)   one dataset: outcome Y, treatment A, covariates V1, V2, ...
    diagnose(df)               sample size, treatment, outcome, covariate balance and overlap
    diagnose_acic(setting)     diagnose() for every dataset of the used DGPs

Run from the repository root to write the diagnostics:
    python -m src.data.dataloader_simple
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.models.models import LEARNERS
from src.path import DATA_SIMULATION, RESSOURCES_DIR, RESULTS_DIAGNOSTICS

ACIC_KEY_DIR = RESSOURCES_DIR / "acic2019-ref" / "ACICDataChallenge2019"

# DGPs with continuous outcome, 100 datasets each
ACIC_DGPS = {
    "low": [29, 30, 31, 32, 37, 38, 39, 40, 57, 58, 59, 60, 61, 62, 63, 64],
    "high": list(range(1, 17)),
}


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------

def acic_files(setting: str, dgp: int) -> pd.DataFrame:
    """The 100 datasets of one DGP: filename, DGPid and trueATE, in numerical order."""
    key = pd.read_csv(ACIC_KEY_DIR / f"{setting}Dim_trueATE.csv")
    # key becomes subset of file name and trueATE for selected dpg
    key = key[key["DGPid"] == dgp]
    
    # function that extracts one or more digits from string and returns them as integer to sort files: high1, high2 
    file_number = lambda f: f.str.extract(r"(\d+)", expand=False).astype(int) 
    # sort the files by the extracted number
    return key.sort_values("filename", key=file_number)


def load_acic(setting: str, filename: str) -> pd.DataFrame:
    """One dataset with outcome Y, treatment A and covariates."""
    # the used high-dim files (high1-high1600) end in .CSV, the low-dim files in .csv
    if setting == "high":
        return pd.read_csv(DATA_SIMULATION / "01-acic2019highDIM" / f"{filename}.CSV")
    return pd.read_csv(DATA_SIMULATION / "02_acic2019lowDIM" / f"{filename}.csv")


# ----------------------------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------------------------

def cross_fitted_propensity(x: pd.DataFrame, d: pd.Series) -> np.ndarray:
    """
    P(A = 1 | X) from the lasso logistic regression of the DML lasso learner (penalty by
    internal 5-fold CV), predicted out-of-fold (5 folds) as in DML, so the scores are not
    pushed towards 0 and 1 by in-sample overfitting.
    """
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = clone(LEARNERS["lasso"][1])
    return cross_val_predict(model, x, d, cv=folds, method="predict_proba")[:, 1]


def diagnose(df: pd.DataFrame, y: str = "Y", d: str = "A") -> dict:
    """One row of diagnostics for one dataset."""
    x = df.drop(columns=[y, d])
    treated, control = x[df[d] == 1], x[df[d] == 0]

    # absolute standardised mean differences (covariates with zero variance are skipped)
    pooled_sd = np.sqrt((treated.var() + control.var()) / 2)
    smd = ((treated.mean() - control.mean()) / pooled_sd.replace(0, np.nan)).abs().dropna()

    # overlap: cross-fitted propensity score and effective sample size of the IPW weights
    m = cross_fitted_propensity(x, df[d])
    weights = np.where(df[d] == 1, 1 / m, 1 / (1 - m))

    return {
        "n": len(df),
        "p": x.shape[1],
        "p_to_n": x.shape[1] / len(df),
        "n_missing": int(df.isna().sum().sum()),
        "pct_treated": 100 * df[d].mean(),
        "y_mean": df[y].mean(),
        "y_sd": df[y].std(),
        "y_min": df[y].min(),
        "y_max": df[y].max(),
        "y_skew": df[y].skew(),
        "smd_mean": smd.mean(),
        "smd_max": smd.max(),
        "pct_smd_above_0_1": 100 * (smd > 0.1).mean(),
        "m_logloss": log_loss(df[d], m),
        "m_min": m.min(),
        "m_p01": np.quantile(m, 0.01),
        "m_p99": np.quantile(m, 0.99),
        "m_max": m.max(),
        "pct_m_extreme": 100 * ((m < 0.05) | (m > 0.95)).mean(),
        "ess_pct": 100 * weights.sum() ** 2 / (weights ** 2).sum() / len(df),
    }


def diagnose_acic(setting: str) -> pd.DataFrame:
    """diagnose() for all 1,600 datasets of one setting, one row per dataset."""
    rows = []
    for dgp in ACIC_DGPS[setting]:
        for row in acic_files(setting, dgp).itertuples():
            df = load_acic(setting, row.filename)
            info = {"setting": setting, "dgp": dgp, "file": row.filename, "true_ate": row.trueATE}
            rows.append({**info, **diagnose(df)})
        print(f"{setting} DGP {dgp} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS_DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    diagnostics = pd.concat([diagnose_acic("low"), diagnose_acic("high")], ignore_index=True)
    diagnostics.to_csv(RESULTS_DIAGNOSTICS / "acic_diagnostics_simple.csv", index=False)

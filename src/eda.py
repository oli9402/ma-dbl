"""
Exploratory data analysis: numbers for chapters 6 (ACIC 2019) and 7 (case study).

    python -m src.eda             writes results/eda/eda.csv if missing, prints case study statistics
    python -m src.eda --acic-eda  first recompute results/eda/eda.csv from the ACIC datasets

ACIC descriptives: one row per dataset of ACIC_DGPS (100 per DGP, 3,200 in total), overlap
diagnostics from the IPW lasso baseline in results/experiments/baseline_results.csv.
Figures: notebooks/acic/figures and notebooks/case_study/figures.
"""

import argparse

import numpy as np
import pandas as pd
from src.data.dataloader_simple import ACIC_DGPS, acic_files, load_acic
from src.path import DATA_CASE_STUDY, RESULTS_EDA, RESULTS_EXPERIMENTS

EDA_FILE = RESULTS_EDA / "eda.csv"
EDA_FILE_CS = RESULTS_EDA / "eda_case_study.csv"
PANEL_FILE = DATA_CASE_STUDY / "nachtigall_panel.csv"
CAPMF_FILE = DATA_CASE_STUDY / "02-CAPMF" / "capmf.csv"
EXCLUDED = ["PER", "ROU", "USA", "EU27_2020"]   # as in nachtigall_replication_data.py

# ---------------------------------------------------------------------------
# ACIC 2019
# ---------------------------------------------------------------------------
def acic_eda_table() -> pd.DataFrame:
    """
    Generates descriptive satistiscts per DGA. Uses functions and Defintions from dataloader_simple.py.
    """

    rows = []
    # two settings
    for s in ['low', 'high']:

        #ACIC dict with keys low and high and DGP ids as values
        for g in ACIC_DGPS[s]:

            # for each setting and DPG acic creates a tuple for each file with filname, DGP id and trueATE. -> loops through them 
            for r in acic_files(s, g).itertuples():
                # load dataset for setting s and file r.filename
                df = load_acic(s, r.filename)
                #drops treatment and outcome
                x = df.drop(columns=['Y', 'A'])
                # separates treated and control units
                t, c = x[df.A == 1], x[df.A == 0]
                # pooled standard deviation per covariate 
                sd  = np.sqrt((t.var() + c.var()) / 2)
                smd = ((t.mean() - c.mean()) / sd.replace(0, np.nan)).abs().dropna()
                nu  = x.nunique()
                rows.append(dict(
                    setting=s, dgp=g, file=r.filename, ate=r.trueATE,
                    n=len(df), p=x.shape[1], treated=100*df.A.mean(),
                    ysd=df.Y.std(), yskew=df.Y.skew(),
                    smd=smd.mean(), smdmax=smd.max(), smd01=100*(smd > 0.1).mean(),
                    miss=int(df.isna().sum().sum()), binary=100*(nu == 2).mean()))
    d = pd.DataFrame(rows)

    # add overlap from baseline results estimated with lasso 
    bl = pd.read_csv(RESULTS_EXPERIMENTS / 'baseline_results.csv')
    ov = bl[(bl.model == 'ipw') & (bl.learner == 'lasso')][['file', 'pct_m_extreme', 'ess_pct', 'm_min', 'm_max']]
    d = d.merge(ov, on='file')
    RESULTS_EDA.mkdir(parents=True, exist_ok=True)
    d.to_csv(EDA_FILE, index=False)
    return d



# ---------------------------------------------------------------------------
# Case study
# ---------------------------------------------------------------------------

def load_panel() -> pd.DataFrame:
    return pd.read_csv(PANEL_FILE)


def capmf_missing_by_year() -> pd.Series:
    """Share of missing instrument scores (56 LEV3 instruments) per year, sample countries."""
    raw = pd.read_csv(CAPMF_FILE, low_memory=False)
    raw = raw[raw["CLIM_ACT_POL"].str.startswith("LEV3_") & ~raw["REF_AREA"].isin(EXCLUDED)]
    raw = raw.drop_duplicates(["REF_AREA", "TIME_PERIOD", "CLIM_ACT_POL"])
    raw = raw[raw["TIME_PERIOD"].between(2000, 2021)]
    return 100 * raw["OBS_VALUE"].isna().groupby(raw["TIME_PERIOD"]).mean()


def case_summary(panel: pd.DataFrame) -> None:
    variables = ["log_ghg", "log_co2", "capmf_lag_raw", "log_gdp", "hp_cycle", "log_pop",
                 "imports", "services", "rule_of_law", "log_energy_intensity"]
    g = panel.groupby("ISO")
    rows = []
    for v in variables:
        within = panel[v] - g[v].transform("mean")
        within_tw = within - within.groupby(panel["year"]).transform("mean")
        rows.append({"variable": v, "mean": panel[v].mean(), "sd": panel[v].std(),
                     "min": panel[v].min(), "max": panel[v].max(),
                     "sd_between": g[v].mean().std(), "sd_within": within.std(),
                     "share_within_var": within.var() / panel[v].var(),
                     "share_within_tw": within_tw.var() / panel[v].var()})
    print("\nMissing CAPMF instrument scores (%) by year")
    print(capmf_missing_by_year().round(1).to_string())
    pd.DataFrame(rows).round(3).to_csv(EDA_FILE_CS, index=False)

def main():
    #acic_eda_table()
    panel = load_panel()
    case_summary(panel)

if __name__ == "__main__":
    main()
    
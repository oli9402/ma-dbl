"""
Exploratory data analysis: numbers and figures for chapters 6 (ACIC 2019) and 7 (case study).

    python -m src.eda                     figures + printed summary statistics
    python -m src.eda --acic-diagnostics  first recompute the ACIC diagnostics (about 15 min)

ACIC diagnostics: diagnose() of src.data.dataloader_simple on every dataset used in
results/experiments/dml_results.csv (30 per DGP), plus covariate type and correlation measures.
Figures are written to MasterThesis_DML/figures as PDF.
"""

import argparse
import os
import warnings
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.path import DATA_CASE_STUDY, RESULTS_DIAGNOSTICS, RESULTS_EXPERIMENTS, THESIS_DIR

FIG_DIR = THESIS_DIR / "figures"
ACIC_DIAG_FILE = RESULTS_DIAGNOSTICS / "acic_diagnostics_experiment_files.csv"
PANEL_FILE = DATA_CASE_STUDY / "nachtigall_panel.csv"
CAPMF_FILE = DATA_CASE_STUDY / "02-CAPMF" / "capmf.csv"
EXCLUDED = ["PER", "ROU", "USA", "EU27_2020"]   # as in nachtigall_replication_data.py

# print-friendly style: one accent, grey context, recessive axes
ACCENT, ACCENT_2, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#b4b2ab", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


# ---------------------------------------------------------------------------
# ACIC 2019
# ---------------------------------------------------------------------------

def _acic_one(args) -> dict:
    from src.data.dataloader_simple import diagnose, load_acic

    setting, dgp, file, ate = args
    warnings.filterwarnings("ignore")
    df = load_acic(setting, file)
    x = df.drop(columns=["Y", "A"])
    corr = x.loc[:, x.std() > 0].corr().abs().to_numpy()
    pairs = corr[np.triu_indices_from(corr, 1)]
    n_unique = x.nunique()
    return {
        "setting": setting, "dgp": dgp, "file": file, "true_ate": ate, **diagnose(df),
        "pct_binary_cov": 100 * (n_unique == 2).mean(),
        "pct_discrete_cov": 100 * ((n_unique > 2) & (n_unique <= 10)).mean(),
        "corr_abs_mean": float(np.nanmean(pairs)),
        "corr_abs_max": float(np.nanmax(pairs)),
        "pct_pairs_corr_above_0_5": float(100 * np.nanmean(pairs > 0.5)),
        "pct_pairs_corr_above_0_9": float(100 * np.nanmean(pairs > 0.9)),
        "corr_y_max": float(x.corrwith(df["Y"]).abs().max()),
        "corr_a_max": float(x.corrwith(df["A"]).abs().max()),
        "naive_diff": float(df.loc[df.A == 1, "Y"].mean() - df.loc[df.A == 0, "Y"].mean()),
        "n_duplicates": int(df.duplicated().sum()),
    }


def acic_diagnostics() -> pd.DataFrame:
    """Diagnostics of every ACIC dataset used in the experiments, one row per dataset."""
    r = pd.read_csv(RESULTS_EXPERIMENTS / "dml_results.csv")
    r = r[r["dataset"].str.startswith("acic")].drop_duplicates("file")
    jobs = [(s.replace("acic_", ""), int(g), f, a)
            for s, g, f, a in r[["dataset", "dgp", "file", "true_ate"]].itertuples(index=False)]
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        rows = pool.map(_acic_one, jobs, chunksize=4)
    out = pd.DataFrame(rows)
    out.to_csv(ACIC_DIAG_FILE, index=False)
    return out


def acic_summary(diag: pd.DataFrame) -> None:
    cols = ["n", "p", "p_to_n", "pct_treated", "true_ate", "y_sd", "y_skew", "smd_mean", "smd_max",
            "pct_smd_above_0_1", "m_min", "m_max", "pct_m_extreme", "ess_pct", "pct_binary_cov",
            "corr_abs_mean", "corr_abs_max", "pct_pairs_corr_above_0_9", "n_missing", "n_duplicates"]
    print("\nACIC per setting (median [min, max] over datasets)")
    for setting, g in diag.groupby("setting"):
        print(f"\n{setting}: {g['dgp'].nunique()} DGPs, {len(g)} datasets")
        q = g[cols].agg(["median", "min", "max"]).T.round(3)
        print(q.to_string())
    print("\nACIC per DGP (medians)")
    per_dgp = diag.groupby(["setting", "dgp"])[
        ["n", "p", "pct_treated", "true_ate", "y_sd", "smd_mean", "pct_m_extreme", "ess_pct",
         "naive_diff"]].median()
    print(per_dgp.round(2).to_string())


def fig_acic_overlap(diag: pd.DataFrame) -> None:
    """Effective sample size of the IPW weights per DGP: median and range over datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2), sharey=True)
    for ax, (setting, label) in zip(axes, [("high", "High-dimensional"), ("low", "Low-dimensional")]):
        g = diag[diag["setting"] == setting]
        stats = g.groupby("dgp")["ess_pct"].agg(["median", "min", "max"])
        pos = np.arange(len(stats))
        ax.vlines(pos, stats["min"], stats["max"], color=GREY, linewidth=2)
        ax.scatter(pos, stats["median"], s=22, color=ACCENT, zorder=3)
        ax.set_xticks(pos, stats.index.astype(int), fontsize=7, rotation=90 if setting == "low" else 0)
        ax.set_title(label, loc="left", color=INK)
        ax.set_xlabel("DGP")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Effective sample size (\\% of n)")
    fig.savefig(FIG_DIR / "acic_overlap_ess.pdf")
    plt.close(fig)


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
        rows.append({"variable": v, "mean": panel[v].mean(), "sd": panel[v].std(),
                     "min": panel[v].min(), "max": panel[v].max(),
                     "sd_between": g[v].mean().std(), "sd_within": within.std(),
                     "share_within_var": within.var() / panel[v].var()})
    print("\nCase study: descriptive statistics")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nMissing CAPMF instrument scores (%) by year")
    print(capmf_missing_by_year().round(1).to_string())


def fig_case_trends(panel: pd.DataFrame) -> None:
    """(a) CAPMF stringency over time, (b) GHG emissions relative to 2001, by country."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8))

    ax = axes[0]
    by_year = panel.groupby("year")["capmf_raw"]
    q = by_year.quantile([0.1, 0.9]).unstack()
    ax.fill_between(q.index, q[0.1], q[0.9], color=ACCENT, alpha=0.15, linewidth=0)
    ax.plot(by_year.mean().index, by_year.mean(), color=ACCENT)
    ax.axvline(2010, color=MUTED, linewidth=0.8, linestyle=":")
    ax.annotate("fossil fuel subsidy\ninstruments coded from 2010", xy=(2010, 0.4), xytext=(2011, 0.25),
                fontsize=7, color=MUTED)
    ax.set_title("(a) CAPMF stringency (0--10)", loc="left", color=INK)
    ax.set_ylim(0, None)
    ax.text(2001, q.loc[2003, 0.9] + 0.3, "mean, 10th--90th percentile", fontsize=7, color=MUTED)

    ax = axes[1]
    base = panel[panel["year"] == 2001].set_index("ISO")["log_ghg"]
    rel = panel.assign(rel=100 * (np.exp(panel["log_ghg"] - panel["ISO"].map(base)) - 1))
    for _, c in rel.groupby("ISO"):
        ax.plot(c["year"], c["rel"], color=GREY, linewidth=0.6, alpha=0.7)
    med = rel.groupby("year")["rel"].median()
    ax.plot(med.index, med, color=ACCENT)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_title("(b) GHG emissions, % change since 2001", loc="left", color=INK)
    ax.set_ylim(-60, 200)
    ax.text(2002, 150, "countries (grey), median (blue)", fontsize=7, color=MUTED)

    for ax in axes:
        ax.set_xticks([2001, 2006, 2011, 2016, 2021])
    fig.savefig(FIG_DIR / "case_trends.pdf")
    plt.close(fig)


def fig_case_changes(panel: pd.DataFrame) -> None:
    """Long difference 2001-2021: change in CAPMF vs % change in GHG emissions per country."""
    c = panel.sort_values("year").groupby("ISO").agg(
        c0=("capmf_lag_raw", "first"), c1=("capmf_lag_raw", "last"),
        g0=("log_ghg", "first"), g1=("log_ghg", "last"))
    c["d_capmf"] = c["c1"] - c["c0"]
    c["d_ghg"] = 100 * (np.exp(c["g1"] - c["g0"]) - 1)

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.scatter(c["d_capmf"], c["d_ghg"], s=24, color=ACCENT, edgecolor="white", linewidth=0.8, zorder=3)
    slope, intercept = np.polyfit(c["d_capmf"], c["d_ghg"], 1)
    xs = np.linspace(c["d_capmf"].min(), c["d_capmf"].max(), 2)
    ax.plot(xs, intercept + slope * xs, color=MUTED, linewidth=1, linestyle="--")
    label = c[(c["d_ghg"].abs() > 60) | (c["d_capmf"] < 1.5) | (c["d_capmf"] > 4.5) | (c["d_ghg"] < -38)]
    for iso, row in label.iterrows():
        ax.annotate(iso, (row["d_capmf"], row["d_ghg"]), xytext=(4, 2), textcoords="offset points",
                    fontsize=7, color=MUTED)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("Change in CAPMF stringency, 2000--2020 (index points)")
    ax.set_ylabel("Change in GHG emissions, 2001--2021 (%)")
    r = c[["d_capmf", "d_ghg"]].corr().iloc[0, 1]
    ax.text(0.98, 0.95, f"r = {r:.2f}", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    fig.savefig(FIG_DIR / "case_long_changes.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--acic-diagnostics", action="store_true", help="recompute the ACIC diagnostics")
    args = parser.parse_args()

    diag = acic_diagnostics() if args.acic_diagnostics else pd.read_csv(ACIC_DIAG_FILE)
    acic_summary(diag)
    fig_acic_overlap(diag)

    panel = load_panel()
    case_summary(panel)
    fig_case_trends(panel)
    fig_case_changes(panel)
    print(f"\nFigures -> {FIG_DIR}")


if __name__ == "__main__":
    main()

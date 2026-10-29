"""
Shared tables and plots for the result notebooks (LaLonde, ACIC high-dim, ACIC low-dim).
All functions take the rows of dml_results.csv of one dataset.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_FILE = PROJECT_ROOT / "results/experiments/dml_results.csv"
DGP_DESCRIPTION_FILE = PROJECT_ROOT / "results/diagnostics/acic2019_gl_dgp_description.csv"

LEARNERS = ["lasso", "xgboost_random", "xgboost_bayes", "stacking"]
LEARNER_LABELS = {
    "lasso": "Lasso",
    "xgboost_random": "XGB random",
    "xgboost_bayes": "XGB Bayes",
    "stacking": "Stacking",
    "linear": "Linear",
}
# Colour follows the learner in every plot (validated categorical palette, adjacent pairs).
COLORS = {
    "lasso": "#2a78d6",
    "xgboost_random": "#eb6834",
    "xgboost_bayes": "#1baf7a",
    "stacking": "#eda100",
    "linear": "#e87ba4",
}
STACK_BASE = ["linear", "lasso", "xgboost_bayes"]
MODELS = ["irm", "plr"]
MODEL_LABELS = {"irm": "IRM", "plr": "PLR"}
TUNED = ["xgboost_random", "xgboost_bayes"]

# Single-hue sequential ramp (light -> dark blue) for magnitudes in heatmaps.
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])

TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "font.size": 10,
    })
    pd.set_option("display.precision", 3)
    pd.set_option("display.width", 200)


def load_results(dataset: str) -> pd.DataFrame:
    """
    Successful rows of one dataset (lalonde, acic_high, acic_low) with derived columns.
    """
    df = pd.read_csv(RESULTS_FILE)
    df = df[(df["dataset"] == dataset) & (df["status"] == "success")].copy()
    if df["dgp"].notna().any():
        df["dgp"] = df["dgp"].astype(int)
    df["abs_bias"] = df["bias"].abs()
    df["ci_length"] = df["ci_upper"] - df["ci_lower"]
    df["covered"] = df["covered"].astype(bool)
    df["learner"] = pd.Categorical(df["learner"], LEARNERS, ordered=True)
    return df


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per model x learner: bias, RMSE, coverage (with Monte Carlo SE), CI length, runtime.
    """
    def agg(g):
        n = len(g)
        coverage = g["covered"].mean()
        return pd.Series({
            "n": n,
            "mean bias": g["bias"].mean(),
            "mean |bias|": g["abs_bias"].mean(),
            "RMSE": np.sqrt((g["bias"] ** 2).mean()),
            "coverage": coverage,
            "coverage MC-SE": np.sqrt(coverage * (1 - coverage) / n),
            "mean CI length": g["ci_length"].mean(),
            "runtime [s]": g["runtime_s"].mean(),
        })

    table = df.groupby(["model", "learner"], observed=True).apply(agg, include_groups=False)
    table["n"] = table["n"].astype(int)
    return table.rename(index=MODEL_LABELS, level=0).rename(index=LEARNER_LABELS, level=1)


def _learner_axis(ax, learners):
    ax.set_xticks(range(len(learners)))
    ax.set_xticklabels([LEARNER_LABELS[l] for l in learners])


def plot_bias_box(df: pd.DataFrame, value: str = "bias", ylabel: str = "bias  (θ̂ − θ)", zero_line: bool = True,
                  zoom: float = 0.025):
    """
    Distribution of a per-dataset quantity per learner, one panel per causal model.
    With zoom, the y-axis shows the central 1 - 2*zoom of all values; the number of
    points outside is written on the plot (they are still part of every table).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, model in zip(axes, MODELS):
        sub = df[df["model"] == model]
        data = [sub.loc[sub["learner"] == l, value].dropna() for l in LEARNERS]
        box = ax.boxplot(data, positions=range(len(LEARNERS)), widths=0.55, patch_artist=True,
                         showfliers=True, flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
                         medianprops={"color": TEXT, "linewidth": 1.5})
        for patch, learner in zip(box["boxes"], LEARNERS):
            patch.set_facecolor(COLORS[learner])
            patch.set_alpha(0.85)
            patch.set_edgecolor("#fcfcfb")
        if zero_line:
            ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
        _learner_axis(ax, LEARNERS)
        ax.set_title(MODEL_LABELS[model])
    if zoom:
        lo, hi = df[value].quantile([zoom, 1 - zoom])
        pad = 0.1 * (hi - lo)
        axes[0].set_ylim(lo - pad, hi + pad)
        for ax, model in zip(axes, MODELS):
            v = df.loc[df["model"] == model, value]
            outside = int(((v < lo - pad) | (v > hi + pad)).sum())
            ax.text(0.99, 0.02, f"{outside} of {len(v)} points outside the shown range", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def plot_coverage(df: pd.DataFrame, nominal: float = 0.95):
    """
    Coverage per learner with a 95% Monte Carlo interval, one panel per causal model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, model in zip(axes, MODELS):
        sub = df[df["model"] == model]
        for i, learner in enumerate(LEARNERS):
            covered = sub.loc[sub["learner"] == learner, "covered"]
            p, n = covered.mean(), len(covered)
            half = 1.96 * np.sqrt(p * (1 - p) / n)
            ax.errorbar(i, p, yerr=half, fmt="o", markersize=8, color=COLORS[learner],
                        ecolor=COLORS[learner], elinewidth=2, capsize=0)
            ax.annotate(f"{p:.0%}", (i, p), xytext=(10, -3), textcoords="offset points", color=TEXT, fontsize=9)
        ax.axhline(nominal, color=MUTED, linewidth=1, linestyle="--")
        ax.text(len(LEARNERS) - 0.5, nominal, " nominal 95%", va="bottom", ha="right", color=MUTED, fontsize=8)
        _learner_axis(ax, LEARNERS)
        ax.set_xlim(-0.5, len(LEARNERS) - 0.3)
        ax.set_title(MODEL_LABELS[model])
    axes[0].set_ylabel("coverage of 95% CI")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    return fig


def per_group_table(df: pd.DataFrame, group: str = "dgp") -> pd.DataFrame:
    """
    RMSE and coverage per group (e.g. DGP) x model x learner, in wide format.
    """
    g = df.groupby([group, "model", "learner"], observed=True)
    table = pd.DataFrame({
        "RMSE": g["bias"].apply(lambda b: np.sqrt((b ** 2).mean())),
        "coverage": g["covered"].mean(),
    })
    return table.unstack("learner")


def relative_rmse(df: pd.DataFrame, group: str = "dgp") -> pd.DataFrame:
    """
    RMSE per group x model x learner divided by the best learner of that group and model (best = 1).
    """
    rmse = per_group_table(df, group)["RMSE"]
    return rmse.div(rmse.min(axis=1), axis=0)


def _column_label(column) -> str:
    parts = column if isinstance(column, tuple) else (column,)
    model = [MODEL_LABELS[p] for p in parts if p in MODEL_LABELS]
    learner = [LEARNER_LABELS.get(p, str(p)) for p in parts if p not in MODEL_LABELS]
    return " · ".join(model + learner)


def plot_heatmap(table: pd.DataFrame, title: str, fmt: str = "{:.2f}", cmap=BLUES, vmin=None, vmax=None,
                 cbar_label: str = "", figsize=None):
    """
    Annotated heatmap of a (rows x learners) table, single-hue colour scale.
    """
    figsize = figsize or (1.5 * table.shape[1] + 2.5, 0.32 * table.shape[0] + 1.4)
    fig, ax = plt.subplots(figsize=figsize)
    values = table.to_numpy(dtype=float)
    im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    for (i, j), v in np.ndenumerate(values):  # values above vmax keep their number, the colour saturates
        if np.isfinite(v):
            r, g, b, _ = im.cmap(im.norm(v))
            dark_cell = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if dark_cell else TEXT)
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels([_column_label(c) for c in table.columns], rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels([" · ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in table.index])
    ax.grid(False)
    ax.set_title(title, loc="left")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(cbar_label)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    return fig


def nuisance_table(df: pd.DataFrame, relative_to: str = "lasso") -> pd.DataFrame:
    """
    Mean out-of-sample nuisance losses per model x learner, as ratio to the lasso loss on the
    same dataset (< 1: better than lasso). Ratios make losses comparable across DGPs.
    """
    columns = ["rmse_ml_g0", "rmse_ml_g1", "rmse_ml_l", "rmse_ml_m", "logloss_ml_m"]
    key = ["file", "model"]
    base = df.loc[df["learner"] == relative_to, key + columns]
    merged = df[key + ["learner"] + columns].merge(base, on=key, suffixes=("", "_base"))
    for col in columns:
        merged[col] = merged[col] / merged[f"{col}_base"]
    table = merged.groupby(["model", "learner"], observed=True)[columns].mean()
    table = table.rename(columns={
        "rmse_ml_g0": "g0 RMSE", "rmse_ml_g1": "g1 RMSE", "rmse_ml_l": "l RMSE",
        "rmse_ml_m": "m RMSE", "logloss_ml_m": "m log-loss",
    })
    return table.rename(index=MODEL_LABELS, level=0).rename(index=LEARNER_LABELS, level=1)


def loss_bias_rank_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Does a lower combined nuisance loss go with a smaller |bias|? Spearman correlation between
    combined_loss and |bias| across the learners of each dataset, averaged per model.
    """
    def corr(g):
        if g["combined_loss"].nunique() < 2:
            return np.nan
        return g["combined_loss"].rank().corr(g["abs_bias"].rank())

    rho = df.groupby(["model", "file"]).apply(corr, include_groups=False)
    out = rho.groupby("model").agg(["mean", "count"]).rename(columns={"mean": "mean Spearman ρ", "count": "datasets"})
    return out.rename(index=MODEL_LABELS)


def stack_weights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean stacking weight per model x nuisance x base learner.
    """
    stack = df[df["learner"] == "stacking"]
    rows = []
    for model in MODELS:
        sub = stack[stack["model"] == model]
        keys = ["ml_g0", "ml_g1", "ml_m"] if model == "irm" else ["ml_l", "ml_m"]
        for key in keys:
            rows.append({
                "model": MODEL_LABELS[model], "nuisance": key.replace("ml_", ""),
                **{name: sub[f"weight_{key}_{name}"].mean() for name in STACK_BASE},
            })
    return pd.DataFrame(rows).set_index(["model", "nuisance"])


def plot_stack_weights(weights: pd.DataFrame):
    """
    Horizontal 100% bars: how the stack splits each nuisance between its base learners.
    """
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(weights) + 1.2))
    labels = [f"{m} · {n}" for m, n in weights.index]
    left = np.zeros(len(weights))
    for name in STACK_BASE:
        values = weights[name].to_numpy()
        ax.barh(labels, values, left=left, color=COLORS[name], edgecolor="#fcfcfb", linewidth=2,
                label=LEARNER_LABELS[name], height=0.6)
        for y, (l, v) in enumerate(zip(left, values)):
            if v >= 0.08:
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8, color=TEXT)
        left += values
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean stacking weight")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25 if len(weights) < 4 else -0.15))
    fig.tight_layout()
    return fig


def stack_vs_base(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stacked estimate vs. each base learner on its own (same folds), per model: mean |bias| and RMSE.
    The linear learner only appears inside the stack, so this is the only place it is evaluated.
    """
    stack = df[df["learner"] == "stacking"]
    rows = []
    for model in MODELS:
        sub = stack[stack["model"] == model]
        for name, theta in [("stacking", sub["theta"])] + [(n, sub[f"theta_{n}"]) for n in STACK_BASE]:
            bias = theta - sub["true_ate"]
            rows.append({"model": MODEL_LABELS[model], "estimator": LEARNER_LABELS[name],
                         "mean |bias|": bias.abs().mean(), "RMSE": np.sqrt((bias ** 2).mean()),
                         "median SE": (sub["se"] if name == "stacking" else sub[f"se_{name}"]).median()})
    return pd.DataFrame(rows).set_index(["model", "estimator"])


def runtime_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean seconds per model x learner, split into tuning and cross-fitting.
    """
    columns = ["tune_outcome_s", "tune_treatment_s", "fit_s", "runtime_s"]
    table = df.groupby(["model", "learner"], observed=True)[columns].mean()
    table.columns = ["tuning outcome", "tuning propensity", "cross-fitting", "total"]
    return table.rename(index=MODEL_LABELS, level=0).rename(index=LEARNER_LABELS, level=1)


def plot_runtime(df: pd.DataFrame):
    """
    Mean total runtime per learner (log scale), one panel per causal model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, model in zip(axes, MODELS):
        means = df[df["model"] == model].groupby("learner", observed=True)["runtime_s"].mean().reindex(LEARNERS)
        ax.bar(range(len(LEARNERS)), means, color=[COLORS[l] for l in LEARNERS], width=0.6, edgecolor="#fcfcfb")
        for i, v in enumerate(means):
            ax.text(i, v, f"{v:.1f} s", ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.set_yscale("log")
        ax.set_yticks([0.3, 1, 3, 10, 30, 100])
        ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
        ax.set_ylim(min(means.min() * 0.5, 0.5), means.max() * 2)
        _learner_axis(ax, LEARNERS)
        ax.set_title(MODEL_LABELS[model])
    axes[0].set_ylabel("mean runtime per dataset [s, log scale]")
    fig.tight_layout()
    return fig


def tuned_params(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per tuned XGBoost nuisance model with its selected hyperparameters.
    """
    rows = []
    for _, row in df[df["learner"].isin(TUNED) & df["tuned_params"].notna()].iterrows():
        for key, params in json.loads(row["tuned_params"]).items():
            rows.append({"file": row["file"], "model": row["model"], "learner": row["learner"],
                         "nuisance": key.replace("ml_", ""), **params})
    out = pd.DataFrame(rows)
    # the propensity model is tuned once per dataset and shared by IRM and PLR
    return out[(out["nuisance"] != "m") | (out["model"] == "irm")]


def plot_tuned_params(params: pd.DataFrame):
    """
    Distribution of the selected max_depth, n_estimators and learning_rate: outcome vs. propensity
    models, random search vs. Bayesian optimisation.
    """
    params = params.assign(kind=np.where(params["nuisance"] == "m", "propensity m", "outcome g / l"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
    specs = [("max_depth", np.arange(0.5, 9.5, 1)), ("n_estimators", np.arange(25, 326, 50)),
             ("learning_rate", np.logspace(np.log10(0.01), np.log10(0.3), 9))]
    for row, kind in enumerate(["outcome g / l", "propensity m"]):
        for col, (name, bins) in enumerate(specs):
            ax = axes[row, col]
            sub = params[params["kind"] == kind]
            data = [sub.loc[sub["learner"] == l, name] for l in TUNED]
            ax.hist(data, bins=bins, color=[COLORS[l] for l in TUNED], label=[LEARNER_LABELS[l] for l in TUNED],
                    edgecolor="#fcfcfb", linewidth=1.5, density=True)
            if name == "learning_rate":
                ax.set_xscale("log")
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"{kind}: {name}", fontsize=10)
    axes[0, 0].legend()
    fig.tight_layout()
    return fig


def by_model(table: pd.DataFrame) -> pd.DataFrame:
    """
    Wide table (rows x learner) with model in the index -> columns ordered model, learner.
    """
    wide = table.unstack("model")
    wide.columns = wide.columns.swaplevel(0, 1)
    columns = [(m, l) for m in MODELS for l in LEARNERS if (m, l) in wide.columns]
    return wide[columns]


def calibration_table(df: pd.DataFrame, group: str = "dgp") -> pd.DataFrame:
    """
    Why is coverage below 95%? Two medians over the groups (e.g. DGPs), per model x learner:
    - SE / SD: mean estimated SE divided by the Monte Carlo SD of theta (1 = SEs are right)
    - |bias| / SD: systematic bias relative to the sampling noise (0 = unbiased; a CI with
      correct SEs then still covers well below 95% once this exceeds about 0.5)
    """
    g = df.groupby([group, "model", "learner"], observed=True)
    sd = g["theta"].std()
    table = pd.DataFrame({
        "SE / SD": (g["se"].mean() / sd),
        "|bias| / SD": (g["bias"].mean().abs() / sd),
    }).groupby(["model", "learner"], observed=True).median()
    return table.rename(index=MODEL_LABELS, level=0).rename(index=LEARNER_LABELS, level=1)


def plot_forest(df: pd.DataFrame, order: list, benchmark: float, xlabel: str = "estimated effect"):
    """
    One estimate with its 95% CI per row (e.g. control group) and learner, one panel per model.
    The dashed line is the benchmark the estimates are compared with.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.75 * len(order) + 1.6), sharey=True, sharex=True)
    offsets = np.linspace(-0.27, 0.27, len(LEARNERS))
    for ax, model in zip(axes, MODELS):
        sub = df[df["model"] == model].set_index(["file", "learner"])
        for row, name in enumerate(order):
            for offset, learner in zip(offsets, LEARNERS):
                if (name, learner) not in sub.index:
                    continue
                r = sub.loc[(name, learner)]
                y = row + offset
                ax.plot([r["ci_lower"], r["ci_upper"]], [y, y], color=COLORS[learner], linewidth=2)
                ax.plot(r["theta"], y, "o", color=COLORS[learner], markersize=7,
                        markeredgecolor="#fcfcfb", markeredgewidth=1.5,
                        label=LEARNER_LABELS[learner] if row == 0 else None)
        ax.axvline(benchmark, color=MUTED, linestyle="--", linewidth=1)
        ax.axvline(0, color=GRID, linewidth=1)
        ax.set_title(MODEL_LABELS[model])
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.text(benchmark, len(order) - 0.45, f" benchmark {benchmark:,.0f}", color=MUTED, fontsize=8, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig

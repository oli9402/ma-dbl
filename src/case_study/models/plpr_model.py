"""
DML extension of the TWFE replication: partially linear panel regression (PLPR),
Clarke and Polselli (2025), DoubleMLPLPR.

Design
- Panel: nachtigall_panel.csv (48 countries, 2001-2021), country = cluster variable
- Y = log GHG, D = lagged CAPMF (standardised), X = controls + year dummies
- Country fixed effects removed by the PLPR approach: fd_exact, wg_approx, cre_general
- Nuisance learners: linear, lasso, XGBoost (tuned with Optuna TPE) -> short stacking
- Cross-fitting: K = 10 folds split by country, n_rep = 10, median theta (DoubleML default)
- SEs clustered by country (DoubleML, cluster data)

Tuning
- XGBoost only, separately for ml_l and ml_m and for each approach, on the transformed data
- Folds split by country (GroupKFold), K = 10, repeated 10 times, loss = RMSE

Run from root:
    python -m src.case_study.models.plpr_model           
"""

import argparse
import json
import time

import doubleml as dml
import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.path import DATA_CASE_STUDY, RESULTS_DIR

# ---------------------------------------------------------------------------
# Data settings
# ---------------------------------------------------------------------------

PANEL_FILE = DATA_CASE_STUDY / "nachtigall_panel.csv"
RESULTS_CASE = RESULTS_DIR / "case_study"

TREATMENT = "capmf_lag"   # lagged CAPMF, standardised
CONTROLS = ["log_gdp", "log_gdp_sq", "hp_cycle", "log_pop", "imports", "services", "rule_of_law"]
OUTCOME = "log_ghg"

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------

SEED = 42
APPROACHES = ["fd_exact", "wg_approx", "cre_general"]
N_FOLDS = 10
N_REP = 10

# Optuna settings, as in the methodological evaluation
N_TRIALS = 50
TUNING_FOLDS = 10
TUNING_REPS = 10

# Learner name -> (outcome model ml_l, treatment model ml_m). D is continuous: both are regressions.
LEARNERS = {
    "linear": (
        make_pipeline(StandardScaler(), LinearRegression()),
        make_pipeline(StandardScaler(), LinearRegression()),
    ),
    # penalty by internal 5-fold CV within each cross-fitting training sample
    "lasso": (
        make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=50000, random_state=SEED)),
        make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=50000, random_state=SEED)),
    ),
    # hyperparameters set by Optuna (TPE), see tune_xgboost
    "xgboost": (
        XGBRegressor(random_state=SEED, n_jobs=1),
        XGBRegressor(random_state=SEED, n_jobs=1),
    ),
}
BASE_LEARNERS = list(LEARNERS)   # short stacking combines all of them
NUISANCES = ["ml_l", "ml_m"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_panel() -> pd.DataFrame:
    return pd.read_csv(PANEL_FILE)


def make_dml_data(panel: pd.DataFrame) -> dml.DoubleMLPanelData:
    """
    Year fixed effects enter as year dummies in X (not covered by the PLPR approaches,
    which only remove the country fixed effect).
    """
    years = pd.get_dummies(panel["year"], prefix="year", drop_first=True, dtype=float)
    df = pd.concat([panel[["ISO", "year", OUTCOME, TREATMENT, *CONTROLS]], years], axis=1)
    return dml.DoubleMLPanelData(
        df, y_col=OUTCOME, d_cols=TREATMENT, t_col="year", id_col="ISO",
        x_cols=CONTROLS + list(years.columns), static_panel=True,
    )


def make_plpr(data: dml.DoubleMLPanelData, approach: str, learner: str, n_folds: int, n_rep: int):
    ml_l, ml_m = LEARNERS[learner]
    return dml.DoubleMLPLPR(
        data, ml_l=clone(ml_l), ml_m=clone(ml_m),
        n_folds=n_folds, n_rep=n_rep, approach=approach, draw_sample_splitting=False,
    )


def transformed_sample(model: dml.DoubleMLPLPR):
    """X, Y, D and country of the transformed data (FD, WG or CRE) the nuisances are fitted on."""
    data = model._dml_data
    groups = data.data[data.id_col].to_numpy()
    return data.x, data.y, data.d, groups


def treatment_col(model: dml.DoubleMLPLPR) -> str:
    """Name of the treatment column after the transformation (e.g. capmf_lag_diff for FD)."""
    return model._dml_data.d_cols[0]


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

def xgb_param_space(trial) -> dict:
    """XGBoost search space, as in the methodological evaluation."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 10, 500, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        # depth 1 (stumps) = additive model without interactions
        "max_depth": trial.suggest_int("max_depth", 1, 6),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
    }


def grouped_splits(groups: np.ndarray, n_folds: int, n_reps: int) -> list:
    """Repeated K-fold split by country: no country is in the training and validation fold at once."""
    splits = []
    for rep in range(n_reps):
        cv = GroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED + rep)
        splits += list(cv.split(np.zeros(len(groups)), groups=groups))
    return splits


def tune_xgboost(x, target, splits, n_trials: int) -> dict:
    """Optuna TPE (10 random start trials), loss = mean RMSE over all validation folds."""
    estimator = LEARNERS["xgboost"][0]

    def objective(trial):
        candidate = clone(estimator).set_params(**xgb_param_space(trial))
        scores = cross_val_score(candidate, x, target, cv=splits,
                                 scoring="neg_root_mean_squared_error", error_score="raise")
        return float(-scores.mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED, n_startup_trials=10))
    study.optimize(objective, n_trials=n_trials)
    return {"params": study.best_params, "rmse": study.best_value}


# ---------------------------------------------------------------------------
# Short stacking
# ---------------------------------------------------------------------------

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def stack_weights(predictions: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Constrained least squares: non-negative weights that sum to one.
    predictions has one column per base learner.
    """
    n_learners = predictions.shape[1]
    scale = np.mean((target - target.mean()) ** 2)   # scale-free objective, helps SLSQP converge
    result = minimize(
        lambda w: np.mean((target - predictions @ w) ** 2) / scale,
        x0=np.full(n_learners, 1 / n_learners),
        method="SLSQP",
        bounds=[(0, 1)] * n_learners,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
    )
    if not result.success:
        raise RuntimeError(f"stacking weights did not converge: {result.message}")
    return result.x


def summary_row(model: dml.DoubleMLPLPR, approach: str, learner: str, y, d, preds: dict) -> dict:
    """theta (median over repetitions), cluster-robust SE, CI and out-of-fold nuisance RMSE."""
    ci = model.confint().iloc[0]
    theta = float(model.coef[0])
    return {
        "approach": approach, "learner": learner,
        "theta": theta, "se": float(model.se[0]),
        "ci_lower": float(ci.iloc[0]), "ci_upper": float(ci.iloc[1]),
        "pct_effect": 100 * (np.exp(theta) - 1),
        "rmse_ml_l": np.mean([rmse(y, preds["ml_l"][:, r]) for r in range(preds["ml_l"].shape[1])]),
        "rmse_ml_m": np.mean([rmse(d, preds["ml_m"][:, r]) for r in range(preds["ml_m"].shape[1])]),
        "n_obs": model._dml_data.n_obs,
    }


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def estimate_approach(data, approach: str, n_folds: int, n_rep: int, n_trials: int, tuning_reps: int):
    """
    One approach: tune XGBoost, fit every base learner on the same folds, then short stacking.
    Returns result rows (base learners + stack), tuned parameters and stacking weights.
    """
    # same country folds for all learners
    np.random.seed(SEED)
    reference = make_plpr(data, approach, "linear", n_folds, n_rep)
    reference.draw_sample_splitting()
    x, y, d, groups = transformed_sample(reference)
    d = d.ravel()

    # tune XGBoost on the transformed data
    splits = grouped_splits(groups, TUNING_FOLDS, tuning_reps)
    tuned = {}
    for key, target in [("ml_l", y), ("ml_m", d)]:
        start = time.time()
        tuned[key] = tune_xgboost(x, target, splits, n_trials)
        print(f"  tuned {key}: RMSE {tuned[key]['rmse']:.4f} ({time.time() - start:.0f}s)")

    # base learners
    rows, base_preds = [], {}
    for learner in BASE_LEARNERS:
        model = make_plpr(data, approach, learner, n_folds, n_rep)
        model.set_sample_splitting(reference.smpls, reference.smpls_cluster)
        if learner == "xgboost":
            for key in NUISANCES:
                model.set_ml_nuisance_params(key, treatment_col(model), tuned[key]["params"])
        model.fit(store_predictions=True)
        base_preds[learner] = {key: model.predictions[key][:, :, 0] for key in NUISANCES}
        rows.append(summary_row(model, approach, learner, y, d, base_preds[learner]))

    # short stacking: weights per nuisance and repetition on the out-of-fold predictions
    stacked, weights = {}, {}
    for key, target in [("ml_l", y), ("ml_m", d)]:
        stacked[key] = np.empty((len(y), n_rep))
        for rep in range(n_rep):
            preds = np.column_stack([base_preds[name][key][:, rep] for name in BASE_LEARNERS])
            w = stack_weights(preds, target)
            stacked[key][:, rep] = preds @ w
            for name, value in zip(BASE_LEARNERS, w):
                weights.setdefault(f"weight_{key}_{name}", []).append(value)

    stack = make_plpr(data, approach, "linear", n_folds, n_rep)
    stack.set_sample_splitting(reference.smpls, reference.smpls_cluster)
    stack.fit(external_predictions={treatment_col(stack): stacked}, store_predictions=True)
    row = summary_row(stack, approach, "stacking", y, d, stacked)
    row.update({name: float(np.mean(values)) for name, values in weights.items()})
    rows.append(row)

    return rows, {key: value["params"] for key, value in tuned.items()}


def main():
    n_rep, n_trials, tuning_reps =  (N_REP, N_TRIALS, TUNING_REPS)

    data = make_dml_data(load_panel())
    rows, tuned = [], {}
    for approach in APPROACHES:
        print(f"\n{approach}")
        start = time.time()
        approach_rows, tuned[approach] = estimate_approach(data, approach, N_FOLDS, n_rep, n_trials, tuning_reps)
        rows += approach_rows
        print(f"  done in {time.time() - start:.0f}s")

    results = pd.DataFrame(rows)
    RESULTS_CASE.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CASE / "plpr_results.csv", index=False)
    with open(RESULTS_CASE / "plpr_tuned_params.json", "w") as f:
        json.dump(tuned, f, indent=2)

    cols = ["approach", "learner", "theta", "se", "ci_lower", "ci_upper", "pct_effect", "rmse_ml_l", "rmse_ml_m", "n_obs"]
    print("\n", results[cols].round(4).to_string(index=False))
    print("\nTWFE benchmark (D'Arcangelo et al. 2024, Table 3 col. 1): -0.120 (0.034), N = 993")
    print(f"Saved -> {RESULTS_CASE}")


if __name__ == "__main__":
    main()

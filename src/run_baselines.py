"""
ACIC 2019 baselines without DML (research question 2), on the same datasets as the DML study:

    diff_means   difference in means, no adjustment
    ols          regression of Y on A and X, coefficient of A (HC1 robust standard errors)
    ipw          Hajek IPW, propensity P(A = 1 | X) from the same classifiers as DML (LEARNERS)

The propensity models are fitted independently of DoubleML: out-of-fold (5 stratified folds)
and truncated at [0.01, 0.99] like the DoubleML IRM default, so the IPW estimate does not use
in-sample (overfitted) scores. XGBoost uses the per-DGP tuned ml_m hyperparameters of
run_experiments.py if the tuning file exists, else the XGBoost defaults (column "tuned").

Each DGP writes one CSV, finished DGPs are skipped. Run from the repository root:
    python -m src.run_baselines
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from src.data.dataloader_simple import ACIC_DGPS, acic_files, load_acic
from src.models.models import LEARNERS, SEED
from src.path import RESULTS_EXPERIMENTS

OUT_DIR = RESULTS_EXPERIMENTS / "baselines"
TUNING_DIR = RESULTS_EXPERIMENTS / "tuned_per_dgp"

TRIM = 0.01  # same as DoubleMLIRM(trimming_threshold=0.01)
N_FOLDS = 5
IPW_LEARNERS = ["lasso", "xgboost_bayes"]


def tuned_propensity_params(setting: str, dgp: int, learner: str) -> dict | None:
    """Tuned ml_m hyperparameters of one DGP from run_experiments.py, None if not available."""
    path = TUNING_DIR / f"tuning_{setting}_dgp{dgp}.json"
    if learner not in ("xgboost_random", "xgboost_bayes") or not path.exists():
        return None
    return json.loads(path.read_text())[learner]["ml_m"]["best_params"]


def ci(theta: float, se: float) -> dict:
    return {"theta": theta, "se": se, "ci_lower": theta - 1.96 * se, "ci_upper": theta + 1.96 * se}


def diff_means(y: np.ndarray, d: np.ndarray) -> dict:
    y1, y0 = y[d == 1], y[d == 0]
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return ci(float(y1.mean() - y0.mean()), float(se))


def ols(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> dict:
    """Coefficient of A in Y ~ 1 + A + X. Fails (rank deficient) if p is too large for n."""
    fit = sm.OLS(y, sm.add_constant(np.column_stack([d, x]), has_constant="add")).fit(cov_type="HC1")
    return ci(float(fit.params[1]), float(fit.bse[1]))


def propensity(x: np.ndarray, d: np.ndarray, classifier) -> np.ndarray:
    """Out-of-fold P(A = 1 | X), truncated like DoubleML."""
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    e = cross_val_predict(clone(classifier), x, d, cv=folds, method="predict_proba")[:, 1]
    return np.clip(e, TRIM, 1 - TRIM)


def ipw(y: np.ndarray, d: np.ndarray, e: np.ndarray) -> dict:
    """
    Hajek IPW (normalised weights). Standard error from the influence function with the
    propensity treated as known, so it ignores the uncertainty of estimating e(X).
    """
    w1, w0 = d / e, (1 - d) / (1 - e)
    mu1, mu0 = np.sum(w1 * y) / np.sum(w1), np.sum(w0 * y) / np.sum(w0)
    psi = w1 * (y - mu1) / w1.mean() - w0 * (y - mu0) / w0.mean()
    result = ci(float(mu1 - mu0), float(psi.std(ddof=1) / np.sqrt(len(y))))

    # overlap diagnostics, same definitions as in DMLExperiment.run
    weights = np.where(d == 1, 1 / e, 1 / (1 - e))
    return {
        **result,
        "m_min": float(e.min()),
        "m_max": float(e.max()),
        "pct_m_extreme": float(100 * ((e < 0.05) | (e > 0.95)).mean()),
        "ess_pct": float(100 * weights.sum() ** 2 / (weights ** 2).sum() / len(d)),
    }


def run_dgp(setting: str, dgp: int) -> str:
    out_file = OUT_DIR / f"baselines_{setting}_dgp{dgp}.csv"
    if out_file.exists():
        return f"{setting} DGP {dgp}: already done"

    # propensity classifier per IPW learner, with the tuned parameters of this DGP if available
    classifiers = {}
    for learner in IPW_LEARNERS:
        params = tuned_propensity_params(setting, dgp, learner)
        clf = clone(LEARNERS[learner][1])
        if params:
            clf.set_params(**params)
        classifiers[learner] = (clf, params is not None)

    rows = []
    with threadpool_limits(limits=1):
        for row in acic_files(setting, dgp).itertuples():
            df = load_acic(setting, row.filename)
            x = df.drop(columns=["Y", "A"]).to_numpy(dtype=float)
            y, d = df["Y"].to_numpy(dtype=float), df["A"].to_numpy(dtype=int)

            estimators = {
                ("diff_means", "none"): lambda: diff_means(y, d),
                ("ols", "none"): lambda: ols(x, y, d),
            }
            for learner, (clf, _) in classifiers.items():
                estimators[("ipw", learner)] = lambda clf=clf: ipw(y, d, propensity(x, d, clf))

            for (model, learner), estimate in estimators.items():
                info = {"setting": setting, "dgp": dgp, "file": row.filename, "true_ate": row.trueATE,
                        "model": model, "learner": learner,
                        "tuned": classifiers[learner][1] if learner in classifiers else None}
                try:
                    result = estimate()
                    result["bias"] = result["theta"] - row.trueATE
                    result["covered"] = result["ci_lower"] <= row.trueATE <= result["ci_upper"]
                    rows.append({**info, **result, "error": None})
                except Exception as e:
                    rows.append({**info, "error": str(e)})

    pd.DataFrame(rows).to_csv(out_file, index=False)
    return f"{setting} DGP {dgp}: {len(rows)} estimations"


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dgps = [(setting, dgp) for setting, ids in ACIC_DGPS.items() for dgp in ids]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for message in pool.map(run_dgp, *zip(*dgps)):
            print(message, flush=True)

    results = pd.concat([pd.read_csv(f) for f in sorted(OUT_DIR.glob("baselines_*.csv"))], ignore_index=True)
    results.to_csv(RESULTS_EXPERIMENTS / "baseline_results.csv", index=False)

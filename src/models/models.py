import json
import time

import doubleml as dml
import numpy as np
import optuna
import pandas as pd
from optuna.samplers import RandomSampler, TPESampler
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, LogisticRegressionCV
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor


SEED = 42

# Optuna settings, identical for random search and Bayesian optimisation.
N_TRIALS = 50
TUNING_CV = 5

# One thread per XGBoost fit: parallelism comes from running several datasets at once.
XGB_N_JOBS = 1

# Learner name -> (outcome model, treatment model).
# The outcome model predicts Y (regressor), the treatment model predicts P(D = 1 | X) (classifier).
LEARNERS = {
    # untuned linear / logistic regression (base learner of the stack only)
    "linear": (
        make_pipeline(StandardScaler(), LinearRegression()),
        make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=5000)),
    ),
    # lasso as benchmark, penalty chosen by internal 5-fold CV on every cross-fitting fold
    "lasso": (
        make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=5000, random_state=SEED)),
        make_pipeline(
            StandardScaler(),
            # C capped at 10: larger C is nearly unpenalised and liblinear stalls on near-separable folds
            LogisticRegressionCV(
                Cs=np.logspace(-4, 1, 20), cv=5, l1_ratios=[1.0], solver="liblinear",
                scoring="neg_log_loss", max_iter=1000, random_state=SEED,
            ),
        ),
    ),
    # XGBoost, hyperparameters set by Optuna random search (see OPTUNA_SAMPLERS)
    "xgboost_random": (
        XGBRegressor(random_state=SEED, n_jobs=XGB_N_JOBS),
        XGBClassifier(random_state=SEED, n_jobs=XGB_N_JOBS, eval_metric="logloss"),
    ),
    # XGBoost, hyperparameters set by Optuna Bayesian optimisation (TPE)
    "xgboost_bayes": (
        XGBRegressor(random_state=SEED, n_jobs=XGB_N_JOBS),
        XGBClassifier(random_state=SEED, n_jobs=XGB_N_JOBS, eval_metric="logloss"),
    ),
}

# Learners tuned with Optuna: same search space, CV and trials, only the sampler differs.
# ACIC: tuned once per DGP on a few datasets (tune_shared), then fixed for all datasets of the DGP.
# LaLonde: tuned per dataset on the full sample (DMLExperiment.tune), then used on all folds.
# The propensity model m(X) is the same nuisance in IRM and PLR, so it is tuned only once.
OPTUNA_SAMPLERS = {
    "xgboost_random": lambda: RandomSampler(seed=SEED),
    "xgboost_bayes": lambda: TPESampler(seed=SEED, n_startup_trials=10),
}

# Short stacking (Ahrens et al., 2024): combine the cross-fitted predictions of these learners.
STACKS = {
    "stacking": ["linear", "lasso", "xgboost_bayes"],
}

# DoubleML IRM score per target estimand. PLR always estimates one constant effect.
IRM_SCORES = {"ATE": "ATE", "ATT": "ATTE"}

# All nuisance functions: g0 / g1 (IRM), l (PLR) and the propensity score m (both).
NUISANCES = ["ml_g0", "ml_g1", "ml_l", "ml_m"]

# Tuning criterion per nuisance: outcome models by MSE, propensity model by log-loss.
TUNING_SCORING = {
    key: "neg_log_loss" if key == "ml_m" else "neg_mean_squared_error" for key in NUISANCES
}

# Columns returned by DMLExperiment.run, identical for every model and learner (NaN if not applicable).
# Stack weights: one column per nuisance x base learner, e.g. weight_ml_m_lasso.
WEIGHT_COLUMNS = list(dict.fromkeys(
    f"weight_{key}_{name}" for stack in STACKS.values() for key in NUISANCES for name in stack
))
# Theta and SE of every base learner on its own (same folds), e.g. theta_linear, se_linear.
BASE_COLUMNS = list(dict.fromkeys(
    f"{stat}_{name}" for stack in STACKS.values() for name in stack for stat in ["theta", "se"]
))
RESULT_COLUMNS = [
    "theta", "se", "ci_lower", "ci_upper",
    "loss_outcome", "loss_treatment", "combined_loss",
    *[f"rmse_{key}" for key in NUISANCES], "logloss_ml_m",
    "m_min", "m_max", "pct_m_extreme", "ess_pct",
    "tune_outcome_s", "tune_treatment_s", "fit_s", "runtime_s",
    "tuned_params", *WEIGHT_COLUMNS, *BASE_COLUMNS,
]


def xgb_param_space(trial):
    """
    XGBoost search space shared by random search and Bayesian optimisation.
    """
    return {
        "n_estimators": trial.suggest_int("n_estimators", 10, 500, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        # depth 1 (stumps) = additive model without interactions
        "max_depth": trial.suggest_int("max_depth", 1, 6),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
    }


def tuning_settings() -> dict:
    """
    Everything that determines a tuning result. Stored with each result, so that results from
    other settings are not reused by accident.
    """
    trial = optuna.create_study(sampler=RandomSampler(seed=SEED)).ask()
    xgb_param_space(trial)
    return {
        "n_trials": N_TRIALS,
        "cv": TUNING_CV,
        "seed": SEED,
        "space": {name: str(dist) for name, dist in trial.distributions.items()},
    }


def nuisance_sample(key: str, x: np.ndarray, y: np.ndarray, d: np.ndarray):
    """
    Covariates and target a nuisance function is fitted on.
    g0 / g1: outcome of the control / treated units, l: outcome of all units, m: treatment of all units.
    """
    if key == "ml_g0":
        return x[d == 0], y[d == 0]
    if key == "ml_g1":
        return x[d == 1], y[d == 1]
    return (x, d) if key == "ml_m" else (x, y)


def tune_shared(datasets: list, key: str, learner: str) -> dict:
    """
    One Optuna study for one nuisance function on several datasets, given as (x, y, d) arrays.
    Every trial evaluates the same hyperparameters on all datasets. Its loss is the mean over the
    CV folds of a dataset, averaged over the datasets, and this is what the sampler learns from.
    Returns the best hyperparameters, their loss, the seconds and all trials.
    """
    samples = [nuisance_sample(key, *dataset) for dataset in datasets]
    estimator = LEARNERS[learner][1 if key == "ml_m" else 0]
    # same folds for every trial and sampler
    cv = KFold(n_splits=TUNING_CV, shuffle=True, random_state=SEED)

    def objective(trial):
        candidate = clone(estimator).set_params(**xgb_param_space(trial))
        losses = [
            -cross_val_score(
                candidate, x, target, cv=cv, scoring=TUNING_SCORING[key], error_score="raise",
            ).mean()
            for x, target in samples
        ]
        trial.set_user_attr("dataset_losses", [float(loss) for loss in losses])
        return float(np.mean(losses))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=OPTUNA_SAMPLERS[learner]())
    start = time.time()
    study.optimize(objective, n_trials=N_TRIALS)

    return {
        "best_params": study.best_params,
        "best_loss": study.best_value,
        "best_trial": study.best_trial.number,
        "tune_s": time.time() - start,
        "trials": [
            {"trial": t.number, "loss": t.value, "params": t.params, **t.user_attrs} for t in study.trials
        ],
    }


# Every experiment = one causal model x learner x splitting setting.
# The stack is listed last, so it can reuse the fitted base learners of the same dataset.
EXPERIMENTS = [
    {"model": model, "learner": learner, "n_folds": n_folds, "n_rep": 1}
    for model in ["irm", "plr"]
    for learner in ["lasso", "xgboost_random", "xgboost_bayes", "stacking"]
    for n_folds in [5]
]


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def stack_weights(predictions: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Constrained least squares: non-negative weights that sum to one.
    predictions has one column per base learner.
    """
    n_learners = predictions.shape[1]
    # Scale-free objective (MSE relative to the variance of the target): with raw squared errors on
    # outcomes in the thousands (e.g. earnings in USD) SLSQP stops at once and returns the start values.
    scale = np.mean((target - target.mean()) ** 2)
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


class DMLExperiment:

    def __init__(self):
        # Fitted models of the current dataset, reused by short stacking.
        self._cache = {}
        self._cache_df = None
        # Tuned propensity parameters of the current dataset: learner -> (params, tuning seconds).
        self._propensity = {}

    def outcome_model(self, learner: str):
        """
        Returns outcome model object defined in LEARNERS
        """
        return LEARNERS[learner][0]

    def treatment_model(self, learner: str):
        """
        Returns treatment model object defined in LEARNERS
        """
        return LEARNERS[learner][1]

    def nuisance_keys(self, model_type: str) -> list:
        return ["ml_g0", "ml_g1", "ml_m"] if model_type == "irm" else ["ml_l", "ml_m"]

    def build_model(self, data, experiment: dict, learner: str):
        """
        Set up an (unfitted) DoubleML model. Seeding before construction gives every learner
        the same sample splits. The IRM score follows experiment["estimand"] (default ATE).
        """
        # DoubleML draws the sample splits with numpy.
        np.random.seed(SEED)

        if experiment["model"] == "irm":
            return dml.DoubleMLIRM(
                data,
                ml_g=self.outcome_model(learner),
                ml_m=self.treatment_model(learner),
                n_folds=experiment["n_folds"],
                n_rep=experiment["n_rep"],
                score=IRM_SCORES[experiment.get("estimand", "ATE")],
            )
        return dml.DoubleMLPLR(
            data,
            ml_l=self.outcome_model(learner),
            ml_m=self.treatment_model(learner),
            n_folds=experiment["n_folds"],
            n_rep=experiment["n_rep"],
        )

    def optuna_tune(self, model, scoring: dict, learner: str) -> dict:
        """
        Optuna tuning of the nuisance models in scoring (nuisance -> sklearn scorer) on one dataset.
        Returns the best hyperparameters per nuisance.
        """
        tuning_res = model.tune_ml_models(
            ml_param_space={key: xgb_param_space for key in scoring},
            scoring_methods=scoring,
            cv=TUNING_CV,
            optuna_settings={
                "n_trials": N_TRIALS,
                "sampler": OPTUNA_SAMPLERS[learner](),
                "verbosity": optuna.logging.WARNING,
            },
            return_tune_res=True,
        )
        # one entry per treatment variable, here only one
        return {key: res.best_params for key, res in tuning_res[0].items()}

    def tune(self, model, model_type: str, learner: str, d_col: str) -> dict:
        """
        Tune all nuisance models on one dataset (LaLonde), scored as in TUNING_SCORING.
        The propensity model is tuned once per dataset and reused by the other causal model;
        its tuning seconds are reported in both rows, so each row shows the full cost.
        Returns the tuning seconds and the tuned hyperparameters.
        """
        outcome_keys = [key for key in self.nuisance_keys(model_type) if key != "ml_m"]
        start = time.time()
        tuned = self.optuna_tune(model, {key: TUNING_SCORING[key] for key in outcome_keys}, learner)
        tune_outcome_s = time.time() - start

        if learner not in self._propensity:
            start = time.time()
            best = self.optuna_tune(model, {"ml_m": TUNING_SCORING["ml_m"]}, learner)
            self._propensity[learner] = (best["ml_m"], time.time() - start)
        tuned["ml_m"], tune_treatment_s = self._propensity[learner]

        # Every tune_ml_models call resets the nuisances it does not tune to the learner defaults,
        # so all tuned parameters are set again at the end.
        for key, params in tuned.items():
            model.set_ml_nuisance_params(key, d_col, params)

        return {"tune_outcome_s": tune_outcome_s, "tune_treatment_s": tune_treatment_s, "tuned_params": tuned}

    def fit_learner(self, data, experiment: dict, learner: str, d_col: str):
        """
        Set the hyperparameters and fit one DoubleML model.
        experiment["tuned"] (learner -> nuisance -> hyperparameters) holds hyperparameters that were
        tuned beforehand (ACIC). Without it, the learner is tuned on this dataset (LaLonde).
        Returns (model, info) with tuning / fitting seconds and the tuned hyperparameters.
        Tuning beforehand costs 0 seconds here, its seconds are stored with the tuning results.
        """
        key = (experiment["model"], learner, experiment["n_folds"], experiment["n_rep"])
        if key not in self._cache:
            model = self.build_model(data, experiment, learner)

            info = {"tune_outcome_s": 0.0, "tune_treatment_s": 0.0, "tuned_params": None}
            if learner in OPTUNA_SAMPLERS:
                if experiment.get("tuned") is None:
                    info.update(self.tune(model, experiment["model"], learner, d_col))
                else:
                    params = experiment["tuned"][learner]
                    info["tuned_params"] = {k: params[k] for k in self.nuisance_keys(experiment["model"])}
                    for k, nuisance_params in info["tuned_params"].items():
                        model.set_ml_nuisance_params(k, d_col, nuisance_params)

            start = time.time()
            model.fit(store_predictions=True)
            info["fit_s"] = time.time() - start

            self._cache[key] = (model, info)
        return self._cache[key]

    def fit_stack(self, data, experiment: dict, learner: str, y: np.ndarray, d: np.ndarray, d_col: str):
        """
        Short stacking: weight the cross-fitted base learner predictions per nuisance and
        repetition, then estimate theta with the stacked predictions on the same folds.
        Returns (model, info): seconds incl. the base learners, the weights (mean over repetitions)
        and the estimates of the base learners.
        """
        base = {name: self.fit_learner(data, experiment, name, d_col) for name in STACKS[learner]}

        info = {
            "tune_outcome_s": sum(base_info["tune_outcome_s"] for _, base_info in base.values()),
            "tune_treatment_s": sum(base_info["tune_treatment_s"] for _, base_info in base.values()),
            "tuned_params": None,
        }

        # estimate of each base learner on its own, to compare with the stacked estimate
        for name, (base_model, _) in base.items():
            info[f"theta_{name}"] = float(base_model.coef[0])
            info[f"se_{name}"] = float(base_model.se[0])

        start = time.time()
        external = {}
        for key in self.nuisance_keys(experiment["model"]):
            # g0 / g1 are only fitted on the control / treated units
            if key == "ml_g0":
                mask = d == 0
            elif key == "ml_g1":
                mask = d == 1
            else:
                mask = np.ones_like(d, dtype=bool)
            target = d if key == "ml_m" else y

            stacked = np.empty((len(y), experiment["n_rep"]))
            rep_weights = []
            for rep in range(experiment["n_rep"]):
                predictions = np.column_stack([model.predictions[key][:, rep, 0] for model, _ in base.values()])
                weights = stack_weights(predictions[mask], target[mask])
                stacked[:, rep] = predictions @ weights
                rep_weights.append(weights)
            external[key] = stacked

            for name, weight in zip(base, np.mean(rep_weights, axis=0)):
                info[f"weight_{key}_{name}"] = float(weight)

        model = self.build_model(data, experiment, STACKS[learner][0])
        model.set_sample_splitting(next(iter(base.values()))[0].smpls)
        model.fit(external_predictions={d_col: external}, store_predictions=True)

        # cost of the stack = cost of all base learners + weighting + final fit
        info["fit_s"] = time.time() - start + sum(base_info["fit_s"] for _, base_info in base.values())
        return model, info

    def run(self, df: pd.DataFrame, y_col: str, d_col: str, experiment: dict) -> dict:
        """
        Fit one DML model on one dataset and return one result row.
        All columns except outcome and treatment are covariates.
        """
        if df is not self._cache_df:
            self._cache = {}
            self._propensity = {}
            self._cache_df = df

        x_cols = [col for col in df.columns if col not in [y_col, d_col]]
        data = dml.DoubleMLData(df, y_col=y_col, d_cols=d_col, x_cols=x_cols)

        y = df[y_col].to_numpy()
        d = df[d_col].to_numpy()

        if experiment["learner"] in STACKS:
            model, info = self.fit_stack(data, experiment, experiment["learner"], y, d, d_col)
        else:
            model, info = self.fit_learner(data, experiment, experiment["learner"], d_col)

        # Out-of-sample nuisance losses (first repetition), see Bach et al. (2024), Table 4.
        pred = {key: value[:, 0, 0] for key, value in model.predictions.items()}

        if experiment["model"] == "irm":
            y_hat = d * pred["ml_g1"] + (1 - d) * pred["ml_g0"]
        else:
            y_hat = pred["ml_l"]

        loss_outcome = rmse(y, y_hat)
        loss_treatment = rmse(d, pred["ml_m"])

        # overlap of the cross-fitted propensity scores: extreme values and effective sample
        # size of the IPW weights (untrimmed; clipped only to avoid division by zero)
        m_hat = np.clip(pred["ml_m"], 1e-6, 1 - 1e-6)
        ipw = np.where(d == 1, 1 / m_hat, 1 / (1 - m_hat))

        if experiment["model"] == "irm":
            combined_loss = loss_treatment * loss_outcome
        else:
            combined_loss = loss_treatment * (loss_treatment + loss_outcome)

        # RMSE per nuisance, each on the units it is fitted on (g0: controls, g1: treated)
        masks = {"ml_g0": d == 0, "ml_g1": d == 1}
        nuisance_losses = {}
        for key, p in pred.items():
            mask = masks.get(key, np.ones_like(d, dtype=bool))
            target = d if key == "ml_m" else y
            nuisance_losses[f"rmse_{key}"] = rmse(target[mask], p[mask])

        ci = model.confint().iloc[0]

        result = {
            "theta": float(model.coef[0]),
            "se": float(model.se[0]),
            "ci_lower": float(ci.iloc[0]),
            "ci_upper": float(ci.iloc[1]),
            "loss_outcome": loss_outcome,
            "loss_treatment": loss_treatment,
            "combined_loss": combined_loss,
            **nuisance_losses,
            "logloss_ml_m": float(log_loss(d, m_hat)),
            "m_min": float(m_hat.min()),
            "m_max": float(m_hat.max()),
            "pct_m_extreme": float(100 * ((m_hat < 0.05) | (m_hat > 0.95)).mean()),
            "ess_pct": float(100 * ipw.sum() ** 2 / (ipw ** 2).sum() / len(d)),
            **info,
            "runtime_s": info["tune_outcome_s"] + info["tune_treatment_s"] + info["fit_s"],
            "tuned_params": json.dumps(info["tuned_params"], default=str) if info["tuned_params"] else None,
        }
        # fixed column set, so every row of the results CSV has the same columns
        return {col: result.get(col, np.nan) for col in RESULT_COLUMNS}

import time

import doubleml as dml
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42

# Learner name -> (outcome model, treatment model).
# The outcome model predicts Y (regressor), the treatment model predicts P(D = 1 | X) (classifier).
# Tuned learners (CV / GridSearchCV) are refitted inside every cross-fitting fold,
# i.e. hyperparameters are tuned "on folds" (Bach et al., 2024).
LEARNERS = {
    # untuned linear / logistic benchmark
    "linear": (
        make_pipeline(StandardScaler(), LinearRegression()),
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    ),
    # penalty chosen by internal 5-fold CV
    "lasso": (
        make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=5000, random_state=SEED)),
        make_pipeline(StandardScaler(), LogisticRegressionCV(cv=5, max_iter=5000)),
    ),
    # sklearn defaults, no tuning
    "rf_default": (
        RandomForestRegressor(n_estimators=100, random_state=SEED),
        RandomForestClassifier(n_estimators=100, random_state=SEED),
    ),
    # grid search over tree depth as in Bach et al. (2024), Table 1
    "rf_tuned": (
        GridSearchCV(
            RandomForestRegressor(n_estimators=100, random_state=SEED),
            {"max_depth": [4, 5, 6]}, cv=5,
        ),
        GridSearchCV(
            RandomForestClassifier(n_estimators=100, random_state=SEED),
            {"max_depth": [4, 5, 6]}, cv=5, scoring="neg_log_loss",
        ),
    ),
}

# Every experiment = one causal model x learner x splitting setting.
EXPERIMENTS = [
    {"model": model, "learner": learner, "n_folds": n_folds, "n_rep": 1}
    for model in ["irm", "plr"]
    for learner in LEARNERS
    for n_folds in [5]
]


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class DMLExperiment:

    def outcome_model(self, learner: str):
        """
        Returns outcome model: E[Y | X] (PLR) or E[Y | D, X] (IRM).
        """
        return LEARNERS[learner][0]

    def treatment_model(self, learner: str):
        """
        Returns treatment model m(X) = P(D = 1 | X), i.e. the propensity score.
        """
        return LEARNERS[learner][1]

    def run(self, df: pd.DataFrame, y_col: str, d_col: str, experiment: dict) -> dict:
        """
        Fit one DML model on one dataset and return one result row.
        All columns except outcome and treatment are covariates.
        """
        x_cols = [col for col in df.columns if col not in [y_col, d_col]]
        data = dml.DoubleMLData(df, y_col=y_col, d_cols=d_col, x_cols=x_cols)

        # DoubleML draws the sample splits with numpy.
        np.random.seed(SEED)

        if experiment["model"] == "irm":
            model = dml.DoubleMLIRM(
                data,
                ml_g=self.outcome_model(experiment["learner"]),
                ml_m=self.treatment_model(experiment["learner"]),
                n_folds=experiment["n_folds"],
                n_rep=experiment["n_rep"],
            )
        else:
            model = dml.DoubleMLPLR(
                data,
                ml_l=self.outcome_model(experiment["learner"]),
                ml_m=self.treatment_model(experiment["learner"]),
                n_folds=experiment["n_folds"],
                n_rep=experiment["n_rep"],
            )

        start = time.time()
        model.fit(store_predictions=True)
        runtime = time.time() - start

        # Out-of-sample nuisance losses (first repetition), see Bach et al. (2024), Table 4.
        y = df[y_col].to_numpy()
        d = df[d_col].to_numpy()
        pred = {key: value[:, 0, 0] for key, value in model.predictions.items()}

        if experiment["model"] == "irm":
            y_hat = d * pred["ml_g1"] + (1 - d) * pred["ml_g0"]
        else:
            y_hat = pred["ml_l"]

        loss_outcome = rmse(y, y_hat)
        loss_treatment = rmse(d, pred["ml_m"])

        if experiment["model"] == "irm":
            combined_loss = loss_treatment * loss_outcome
        else:
            combined_loss = loss_treatment * (loss_treatment + loss_outcome)

        ci = model.confint().iloc[0]

        return {
            "theta": float(model.coef[0]),
            "se": float(model.se[0]),
            "ci_lower": float(ci.iloc[0]),
            "ci_upper": float(ci.iloc[1]),
            "loss_outcome": loss_outcome,
            "loss_treatment": loss_treatment,
            "combined_loss": combined_loss,
            "runtime_s": runtime,
        }

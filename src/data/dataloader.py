from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class DataLoader:

    def __init__(self, data_dir: str):
        """
        Initialize the data loader.

        Parameters
        ----------
        data_dir : str
            Directory containing the data files.
        """
        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Data directory does not exist: {self.data_dir}"
            )

        if not self.data_dir.is_dir():
            raise NotADirectoryError(
                f"Path is not a directory: {self.data_dir}"
            )

    def list_files(
        self,
        suffix: str = ".csv",
    ) -> list[Path]:
        """
        Return all files with the requested file extension.
        """
        return sorted([
            file
            for file in self.data_dir.iterdir()
            if file.is_file()
            and file.suffix.lower() == suffix.lower()
        ])

    def load_file(
        self,
        file: Path,
    ) -> pd.DataFrame:
        """
        Load CSV, TXT, or Excel files.

        TXT files are currently assumed to follow the
        LaLonde / NSW column structure.
        """
        file = Path(file)

        # If only a filename was supplied, look inside data_dir.
        if not file.is_absolute() and not file.exists():
            file = self.data_dir / file

        if not file.exists():
            raise FileNotFoundError(
                f"File does not exist: {file}"
            )

        suffix = file.suffix.lower()

        if suffix == ".csv":
            return pd.read_csv(file)

        elif suffix == ".txt":

            column_names_lalonde = [
                "treatment",
                "age",
                "education",
                "black",
                "hispanic",
                "married",
                "nodegree",
                "RE74",
                "RE75",
                "RE78",
            ]

            df = pd.read_csv(
                file,
                sep=r"\s+",
                names=column_names_lalonde,
            )

            # Check that treatment really is binary 0/1.
            if not df["treatment"].isin([0, 1]).all():
                raise ValueError(
                    f"Treatment in {file.name} must contain only 0 and 1."
                )

            df["treatment"] = df["treatment"].astype(int)

            return df

        elif suffix in [".xlsx", ".xls"]:
            return pd.read_excel(file)

        else:
            raise ValueError(
                f"Unsupported file format: {suffix}"
            )

    def load_lalonde(
    self,
    control_file: Path,
    treatment_file: str = "nswre74_treated.txt",
    ) -> pd.DataFrame:
        """
        Combine one treatment file with one selected control file.
        """

        # control_file already contains:
        # data/01-LaLonde/control_file.txt
        control_file = Path(control_file)

        # treatment_file is only a filename,
        # so build its path here.
        treatment_path = (
            self.data_dir
            / treatment_file
        )

        df_treatment = self.load_file(
            treatment_path
        )

        df_control = self.load_file(
            control_file
        )

        if not (
            df_treatment["treatment"] == 1
        ).all():
            raise ValueError(
                f"{treatment_path.name} contains "
                f"observations with treatment != 1."
            )

        if not (
            df_control["treatment"] == 0
        ).all():
            raise ValueError(
                f"{control_file.name} contains "
                f"observations with treatment != 0."
            )

        if (
            list(df_treatment.columns)
            != list(df_control.columns)
        ):
            raise ValueError(
                "Treatment and control files "
                "do not have matching columns."
            )

        return pd.concat(
            [
                df_treatment,
                df_control,
            ],
            ignore_index=True,
        )
    def describe_dataset(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
    ) -> dict:
        """
        General dataset diagnostics.

        Includes:
        - sample size
        - number of variables
        - number of covariates
        - covariate/sample ratio
        - missing values
        - duplicates
        - memory usage
        """
        n_rows = len(df)
        n_features = len(feature_cols)

        return {
            "n_rows": n_rows,
            "n_columns": df.shape[1],
            "n_features": n_features,
            "p_to_n_ratio": (
                float(n_features / n_rows)
                if n_rows > 0
                else np.nan
            ),
            "n_missing_total": int(
                df.isna().sum().sum()
            ),
            "missing_pct_total": float(
                df.isna().mean().mean() * 100
            ),
            "n_duplicates": int(
                df.duplicated().sum()
            ),
            "memory_mb": float(
                df.memory_usage(deep=True).sum() / 1024**2
            ),
        }

    def describe_binary_treatment(
        self,
        df: pd.DataFrame,
        treatment_col: str,
    ) -> dict:
        """
        Describe the binary treatment variable.
        """
        if treatment_col not in df.columns:
            raise ValueError(
                f"Treatment column '{treatment_col}' not found."
            )

        treatment = df[treatment_col]

        n_missing = treatment.isna().sum()
        non_missing = treatment.dropna()

        unique_values = sorted(
            non_missing.unique()
        )

        if unique_values != [0, 1]:
            raise ValueError(
                f"Treatment must contain 0 and 1. "
                f"Found: {unique_values}"
            )

        counts = non_missing.value_counts()

        return {
            "treatment_column": treatment_col,
            "treatment_n_missing": int(n_missing),
            "treatment_missing_pct": float(
                n_missing / len(df) * 100
            ),
            "n_control": int(
                counts.get(0, 0)
            ),
            "n_treated": int(
                counts.get(1, 0)
            ),
            "pct_control": float(
                (non_missing == 0).mean() * 100
            ),
            "pct_treated": float(
                (non_missing == 1).mean() * 100
            ),
        }

    def describe_outcome(
        self,
        df: pd.DataFrame,
        outcome_col: str,
    ) -> dict:
        """
        Describe the outcome distribution.
        """
        if outcome_col not in df.columns:
            raise ValueError(
                f"Outcome column '{outcome_col}' not found."
            )

        outcome = df[outcome_col]

        if not pd.api.types.is_numeric_dtype(outcome):
            raise ValueError(
                f"Outcome column '{outcome_col}' must be numeric."
            )

        return {
            "outcome_type": (
                "binary"
                if outcome.nunique(dropna=True) == 2
                else "continuous"
            ),
            "outcome_mean": float(
                outcome.mean()
            ),
            "outcome_median": float(
                outcome.median()
            ),
            "outcome_std": float(
                outcome.std()
            ),
            "outcome_min": float(
                outcome.min()
            ),
            "outcome_max": float(
                outcome.max()
            ),
            "outcome_skewness": float(
                outcome.skew()
            ),
            "outcome_n_missing": int(
                outcome.isna().sum()
            ),
            "outcome_missing_pct": float(
                outcome.isna().mean() * 100
            ),
        }

    def assess_covariate_balance(
        self,
        df: pd.DataFrame,
        treatment_col: str,
        feature_cols: list[str],
    ) -> dict:
        """
        Assess covariate imbalance using absolute
        standardized mean differences (SMD).

        Smaller SMD values indicate better balance between
        treated and control observations.
        """
        treatment = df[treatment_col]
        X = df[feature_cols]

        if treatment.isna().any():
            raise ValueError(
                "Treatment contains missing values."
            )

        if sorted(treatment.unique()) != [0, 1]:
            raise ValueError(
                "Treatment must contain 0 and 1."
            )

        non_numeric_cols = (
            X.select_dtypes(
                exclude="number"
            ).columns.tolist()
        )

        if non_numeric_cols:
            raise ValueError(
                f"Non-numeric features found: {non_numeric_cols}"
            )

        smd_values = []

        for col in feature_cols:

            x_control = df.loc[
                treatment == 0,
                col,
            ].dropna()

            x_treated = df.loc[
                treatment == 1,
                col,
            ].dropna()

            # Need observations in both groups.
            if len(x_control) < 2 or len(x_treated) < 2:
                continue

            mean_control = x_control.mean()
            mean_treated = x_treated.mean()

            var_control = x_control.var(ddof=1)
            var_treated = x_treated.var(ddof=1)

            pooled_sd = np.sqrt(
                (var_control + var_treated) / 2
            )

            # Constant variables cannot produce a meaningful SMD.
            if not np.isfinite(pooled_sd) or pooled_sd == 0:
                continue

            smd = (
                mean_treated - mean_control
            ) / pooled_sd

            smd_values.append(
                abs(smd)
            )

        if not smd_values:
            return {
                "mean_abs_smd": np.nan,
                "median_abs_smd": np.nan,
                "max_abs_smd": np.nan,
                "pct_smd_above_0_10": np.nan,
                "pct_smd_above_0_25": np.nan,
            }

        smd_values = np.asarray(
            smd_values
        )

        return {
            "mean_abs_smd": float(
                smd_values.mean()
            ),
            "median_abs_smd": float(
                np.median(smd_values)
            ),
            "max_abs_smd": float(
                smd_values.max()
            ),
            "pct_smd_above_0_10": float(
                (smd_values > 0.10).mean() * 100
            ),
            "pct_smd_above_0_25": float(
                (smd_values > 0.25).mean() * 100
            ),
        }

    def assess_overlap(
        self,
        df: pd.DataFrame,
        treatment_col: str,
        feature_cols: list[str],
        lower_threshold: float = 0.05,
        upper_threshold: float = 0.95,
    ) -> tuple[dict, pd.DataFrame]:
        """
        Estimate propensity scores and assess overlap.

        Logistic regression estimates:

            P(A = 1 | X)

        Returns overlap statistics and observation-level
        propensity scores.
        """
        if not 0 < lower_threshold < upper_threshold < 1:
            raise ValueError(
                "Thresholds must satisfy "
                "0 < lower_threshold < upper_threshold < 1."
            )

        if treatment_col not in df.columns:
            raise ValueError(
                f"Treatment column '{treatment_col}' not found."
            )

        missing_features = [
            col
            for col in feature_cols
            if col not in df.columns
        ]

        if missing_features:
            raise ValueError(
                f"Feature columns not found: {missing_features}"
            )

        X = df[feature_cols]
        y = df[treatment_col]

        if y.isna().any():
            raise ValueError(
                "Treatment contains missing values."
            )

        if sorted(y.unique()) != [0, 1]:
            raise ValueError(
                "Treatment must contain 0 and 1."
            )

        if X.isna().any().any():
            raise ValueError(
                "Features contain missing values."
            )

        non_numeric_cols = (
            X.select_dtypes(
                exclude="number"
            ).columns.tolist()
        )

        if non_numeric_cols:
            raise ValueError(
                f"Non-numeric features found: {non_numeric_cols}"
            )

        model = Pipeline([
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "logistic_regression",
                LogisticRegression(
                    penalty="l2",
                    C=1.0,
                    solver="lbfgs",
                    max_iter=5000,
                ),
            ),
        ])

        model.fit(X, y)

        # Probability that A = 1.
        propensity_scores = (
            model.predict_proba(X)[:, 1]
        )

        poor_overlap = (
            (propensity_scores < lower_threshold)
            |
            (propensity_scores > upper_threshold)
        )

        # Avoid division by zero for IPW diagnostics.
        epsilon = 1e-6

        clipped_propensity = np.clip(
            propensity_scores,
            epsilon,
            1 - epsilon,
        )

        ipw_weights = np.where(
            y.to_numpy() == 1,
            1 / clipped_propensity,
            1 / (1 - clipped_propensity),
        )

        effective_sample_size = (
            ipw_weights.sum() ** 2
            / np.sum(ipw_weights ** 2)
        )

        summary = {
            "lower_threshold": lower_threshold,
            "upper_threshold": upper_threshold,

            "min_propensity": float(
                propensity_scores.min()
            ),
            "propensity_p01": float(
                np.quantile(propensity_scores, 0.01)
            ),
            "propensity_p05": float(
                np.quantile(propensity_scores, 0.05)
            ),
            "propensity_p25": float(
                np.quantile(propensity_scores, 0.25)
            ),
            "propensity_p50": float(
                np.quantile(propensity_scores, 0.50)
            ),
            "propensity_p75": float(
                np.quantile(propensity_scores, 0.75)
            ),
            "propensity_p95": float(
                np.quantile(propensity_scores, 0.95)
            ),
            "propensity_p99": float(
                np.quantile(propensity_scores, 0.99)
            ),
            "max_propensity": float(
                propensity_scores.max()
            ),

            "mean_propensity": float(
                propensity_scores.mean()
            ),
            "propensity_std": float(
                propensity_scores.std()
            ),

            "pct_below_lower": float(
                (
                    propensity_scores
                    < lower_threshold
                ).mean() * 100
            ),
            "pct_above_upper": float(
                (
                    propensity_scores
                    > upper_threshold
                ).mean() * 100
            ),
            "pct_poor_overlap": float(
                poor_overlap.mean() * 100
            ),

            "effective_sample_size": float(
                effective_sample_size
            ),
            "effective_sample_pct": float(
                effective_sample_size
                / len(df)
                * 100
            ),
        }

        overlap_df = pd.DataFrame({
            "treatment": y.to_numpy(),
            "propensity_score": propensity_scores,
            "poor_overlap": poor_overlap,
            "ipw_weight": ipw_weights,
        })

        return summary, overlap_df

    def assess_dataframe(
        self,
        df: pd.DataFrame,
        treatment_col: str,
        outcome_col: str,
        lower_threshold: float = 0.05,
        upper_threshold: float = 0.95,
    ) -> dict:
        """
        Run all diagnostic methods on one complete causal dataset.

        This prevents duplicated code between ACIC and LaLonde.
        """
        if treatment_col not in df.columns:
            raise ValueError(
                f"Treatment column '{treatment_col}' not found."
            )

        if outcome_col not in df.columns:
            raise ValueError(
                f"Outcome column '{outcome_col}' not found."
            )

        # X contains neither treatment nor outcome.
        feature_cols = [
            col
            for col in df.columns
            if col not in [
                treatment_col,
                outcome_col,
            ]
        ]

        dataset_summary = self.describe_dataset(
            df=df,
            feature_cols=feature_cols,
        )

        treatment_summary = (
            self.describe_binary_treatment(
                df=df,
                treatment_col=treatment_col,
            )
        )

        outcome_summary = self.describe_outcome(
            df=df,
            outcome_col=outcome_col,
        )

        balance_summary = (
            self.assess_covariate_balance(
                df=df,
                treatment_col=treatment_col,
                feature_cols=feature_cols,
            )
        )

        overlap_summary, _ = self.assess_overlap(
            df=df,
            treatment_col=treatment_col,
            feature_cols=feature_cols,
            lower_threshold=lower_threshold,
            upper_threshold=upper_threshold,
        )

        return {
            **dataset_summary,
            **treatment_summary,
            **outcome_summary,
            **balance_summary,
            **overlap_summary,
        }

    def assess_all_files(
        self,
        list_files: list[Path],
        treatment_col: str,
        outcome_col: str,
        output_dir: str,
        output_file: str,
        lower_threshold: float = 0.05,
        upper_threshold: float = 0.95,
    ) -> pd.DataFrame:
        """
        Assess datasets where every file already contains
        treatment, outcome, and covariates.

        Appropriate for ACIC.
        """
        results = []

        total_files = len(list_files)

        for i, file in enumerate(
            list_files,
            start=1,
        ):

            print(
                f"Processing "
                f"{i}/{total_files}: "
                f"{file.name}"
            )

            try:
                df = self.load_file(file)

                diagnostics = self.assess_dataframe(
                    df=df,
                    treatment_col=treatment_col,
                    outcome_col=outcome_col,
                    lower_threshold=lower_threshold,
                    upper_threshold=upper_threshold,
                )

                result = {
                    "file_name": file.name,
                    "status": "success",
                    "error": None,
                    **diagnostics,
                }

            except Exception as e:

                result = {
                    "file_name": file.name,
                    "status": "error",
                    "error": str(e),
                }

            results.append(result)

        return self.save_results(
            results=results,
            output_dir=output_dir,
            output_file=output_file,
        )

    def assess_lalonde_controls(
        self,
        control_files: list[Path],
        treatment_col: str,
        outcome_col: str,
        output_dir: str,
        output_file: str,
        treatment_file: str = "nswre74_treatment.txt",
        lower_threshold: float = 0.05,
        upper_threshold: float = 0.95,
    ) -> pd.DataFrame:
        """
        Assess each LaLonde control sample against the same
        NSW treatment sample.

        One output row is produced for every control sample.
        """
        results = []

        total_files = len(control_files)

        for i, control_file in enumerate(
            control_files,
            start=1,
        ):

            print(
                f"Processing control "
                f"{i}/{total_files}: "
                f"{control_file.name}"
            )

            try:
                # Construct one complete causal dataset.
                df = self.load_lalonde(
                    control_file=control_file,
                    treatment_file=treatment_file,
                )

                diagnostics = self.assess_dataframe(
                    df=df,
                    treatment_col=treatment_col,
                    outcome_col=outcome_col,
                    lower_threshold=lower_threshold,
                    upper_threshold=upper_threshold,
                )

                result = {
                    "treatment_file": treatment_file,
                    "control_file": control_file.name,
                    "status": "success",
                    "error": None,
                    **diagnostics,
                }

            except Exception as e:

                result = {
                    "treatment_file": treatment_file,
                    "control_file": control_file.name,
                    "status": "error",
                    "error": str(e),
                }

            results.append(result)

        return self.save_results(
            results=results,
            output_dir=output_dir,
            output_file=output_file,
        )

    def save_results(
        self,
        results: list[dict],
        output_dir: str,
        output_file: str,
    ) -> pd.DataFrame:
        """
        Save diagnostic results as one CSV file.
        """
        results_df = pd.DataFrame(
            results
        )

        output_dir = Path(
            output_dir
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            output_dir
            / output_file
        )

        results_df.to_csv(
            output_path,
            index=False,
        )

        print()
        print(
            f"Results saved to: {output_path}"
        )

        if "status" in results_df.columns:
            print(
                f"Successful datasets: "
                f"{(results_df['status'] == 'success').sum()}"
                )
            print(
                f"Failed datasets: "
                f"{(results_df['status']== 'error').sum()}"
                )

        return results_df


if __name__ == "__main__":

    # =========================================================
    # ACIC
    # =========================================================

    # loader_acic = DataLoader(
    #     "data/01-Simulation/01-acic2019highDIM"
    # )
    #
    # acic_files = loader_acic.list_files(
    #     suffix=".csv"
    # )
    #
    # acic_summary = loader_acic.assess_all_files(
    #     list_files=acic_files,
    #     treatment_col="A",
    #     outcome_col="Y",
    #     output_dir="results/diagnostics",
    #     output_file="acic_data_diagnostics.csv",
    # )


    # =========================================================
    # LaLonde
    # =========================================================

    loader_lalonde = DataLoader(
        "data/02-LaLonde"
    )

    txt_files = loader_lalonde.list_files(
        suffix=".txt"
    )


    # Everything except the NSW treatment file
    # is treated as a possible control sample.
    control_files = [file for file in txt_files if file.name.lower() != treatment_file.lower()]

    lalonde_summary = (
        loader_lalonde.assess_lalonde_controls(
            control_files=control_files,
            treatment_col="treatment",
            outcome_col="RE78",
            treatment_file="nswre74_treated.txt",
            output_dir="results/diagnostics",
            output_file="lalonde_data_diagnostics.csv",
        )
    )

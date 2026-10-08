"""
Run every experiment on every dataset and write one CSV row per combination.

Run from the repository root:
    python -m src.run_experiments
"""
from pathlib import Path

import pandas as pd

from src.data.dataloader import DataLoader
from src.models.models import EXPERIMENTS, DMLExperiment


LALONDE_DIR = "data/02-LaLonde"
LALONDE_TREATED = "nswre74_treated.txt"
LALONDE_EXPERIMENTAL_CONTROL = "nswre74_control.txt"

ACIC_DIR = "data/01-Simulation/01-acic2019highDIM"
ACIC_TRUE_ATE = "ressources/acic2019-ref/ACICDataChallenge2019/highDim_trueATE.csv"
ACIC_DGPS = range(1, 17)       # the 16 DGPs with continuous outcome
ACIC_FILES_PER_DGP = 2         # up to 100; keep small while testing

OUTPUT_FILE = "results/experiments/dml_results.csv"


def lalonde_datasets():
    """
    Yield one dataset per control file: NSW treated + that control group.
    The target is the experimental ATE (NSW treated vs. NSW experimental control).
    """
    loader = DataLoader(LALONDE_DIR)

    experimental = loader.load_lalonde(
        control_file=loader.data_dir / LALONDE_EXPERIMENTAL_CONTROL,
        treatment_file=LALONDE_TREATED,
    )
    experimental_ate = (
        experimental.loc[experimental["treatment"] == 1, "RE78"].mean()
        - experimental.loc[experimental["treatment"] == 0, "RE78"].mean()
    )

    for control_file in loader.list_files(suffix=".txt"):
        if control_file.name == LALONDE_TREATED:
            continue

        df = loader.load_lalonde(control_file=control_file, treatment_file=LALONDE_TREATED)
        info = {
            "dataset": "lalonde",
            "file": control_file.name,
            "dgp": None,
            "true_ate": experimental_ate,
        }
        yield info, df, "RE78", "treatment"


def acic_datasets():
    """
    Yield the first ACIC_FILES_PER_DGP files of every continuous-outcome DGP.
    Each file already contains outcome Y, treatment A and covariates.
    """
    loader = DataLoader(ACIC_DIR)
    true_ate = pd.read_csv(ACIC_TRUE_ATE)
    true_ate = true_ate[true_ate["DGPid"].isin(ACIC_DGPS)]

    # sort files numerically (high1, high2, ...) and take the first n per DGP
    true_ate["file_number"] = true_ate["filename"].str.replace("high", "").astype(int)
    true_ate = true_ate.sort_values("file_number").groupby("DGPid").head(ACIC_FILES_PER_DGP)

    for row in true_ate.itertuples():
        df = loader.load_file(f"{row.filename}.CSV")
        info = {
            "dataset": "acic",
            "file": row.filename,
            "dgp": row.DGPid,
            "true_ate": row.trueATE,
        }
        yield info, df, "Y", "A"


def run_all(datasets, output_file: str = OUTPUT_FILE):
    """
    Run all EXPERIMENTS on all datasets.
    Each result is appended to the CSV right away; rows that already exist are skipped,
    so an interrupted run can simply be restarted.
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if output_file.exists():
        existing = pd.read_csv(output_file)
        done = set(existing["run_id"])

    experiment = DMLExperiment()

    for info, df, y_col, d_col in datasets:
        for exp in EXPERIMENTS:
            run_id = f"{info['dataset']}|{info['file']}|{exp['model']}|{exp['learner']}|{exp['n_folds']}|{exp['n_rep']}"
            if run_id in done:
                continue

            print(f"Running {run_id}")

            try:
                result = experiment.run(df, y_col, d_col, exp)
                result["bias"] = result["theta"] - info["true_ate"]
                result["covered"] = result["ci_lower"] <= info["true_ate"] <= result["ci_upper"]
                status, error = "success", None
            except Exception as e:
                # same columns as a successful run, so the CSV stays aligned
                result = dict.fromkeys([
                    "theta", "se", "ci_lower", "ci_upper", "loss_outcome", "loss_treatment",
                    "combined_loss", "runtime_s", "bias", "covered",
                ])
                status, error = "error", str(e)

            row = {"run_id": run_id, **info, **exp, **result, "status": status, "error": error}

            pd.DataFrame([row]).to_csv(
                output_file, mode="a", header=not output_file.exists(), index=False,
            )


if __name__ == "__main__":
    run_all(lalonde_datasets())
    run_all(acic_datasets())

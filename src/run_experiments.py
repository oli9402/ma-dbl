"""
Run every experiment on every dataset and write one CSV row per combination.

Datasets are processed in parallel (one process per dataset). Every dataset writes its own
part file, so an interrupted run can simply be restarted; finished rows are skipped.
At the end all part files are merged into OUTPUT_FILE.

Run from the repository root:
    python -m src.run_experiments
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.dataloader import DataLoader
from src.models.models import EXPERIMENTS, RESULT_COLUMNS as MODEL_COLUMNS, DMLExperiment


LALONDE_DIR = "data/02-LaLonde"
LALONDE_TREATED = "nswre74_treated.txt"
LALONDE_EXPERIMENTAL_CONTROL = "nswre74_control.txt"

ACIC_DIR = "data/01-Simulation/01-acic2019highDIM"
ACIC_TRUE_ATE = "ressources/acic2019-ref/ACICDataChallenge2019/highDim_trueATE.csv"
ACIC_DGPS = range(1, 17)       # the 16 DGPs with continuous outcome
ACIC_FILES_PER_DGP = 2         # up to 100; keep small while testing

N_WORKERS = 4                  # parallel processes (Apple M3: 4 performance cores)

PARTS_DIR = "results/experiments/parts"
OUTPUT_FILE = "results/experiments/dml_results.csv"

RESULT_COLUMNS = [*MODEL_COLUMNS, "bias", "covered"]


def load_lalonde(control_file: str):
    loader = DataLoader(LALONDE_DIR)
    df = loader.load_lalonde(control_file=loader.data_dir / control_file, treatment_file=LALONDE_TREATED)
    return df, "RE78", "treatment"


def load_acic(filename: str):
    df = DataLoader(ACIC_DIR).load_file(f"{filename}.CSV")
    return df, "Y", "A"


def lalonde_datasets():
    """
    Yield one dataset per control file: NSW treated + that control group.
    The target is the experimental ATE (NSW treated vs. NSW experimental control).
    Datasets are yielded as (info, load) and only loaded inside the worker.
    """
    loader = DataLoader(LALONDE_DIR)

    experimental, _, _ = load_lalonde(LALONDE_EXPERIMENTAL_CONTROL)
    experimental_ate = (
        experimental.loc[experimental["treatment"] == 1, "RE78"].mean()
        - experimental.loc[experimental["treatment"] == 0, "RE78"].mean()
    )

    for control_file in loader.list_files(suffix=".txt"):
        if control_file.name == LALONDE_TREATED:
            continue

        info = {
            "dataset": "lalonde",
            "file": control_file.name,
            "dgp": None,
            "true_ate": experimental_ate,
        }
        yield info, partial(load_lalonde, control_file.name)


def acic_datasets():
    """
    Yield the first ACIC_FILES_PER_DGP files of every continuous-outcome DGP.
    Each file already contains outcome Y, treatment A and covariates.
    """
    true_ate = pd.read_csv(ACIC_TRUE_ATE)
    true_ate = true_ate[true_ate["DGPid"].isin(ACIC_DGPS)]

    # sort files numerically (high1, high2, ...) and take the first n per DGP
    true_ate["file_number"] = true_ate["filename"].str.replace("high", "").astype(int)
    true_ate = true_ate.sort_values("file_number").groupby("DGPid").head(ACIC_FILES_PER_DGP)

    for row in true_ate.itertuples():
        info = {
            "dataset": "acic",
            "file": row.filename,
            "dgp": row.DGPid,
            "true_ate": row.trueATE,
        }
        yield info, partial(load_acic, row.filename)


def run_dataset(info: dict, load, parts_dir: str = PARTS_DIR) -> str:
    """
    Run all EXPERIMENTS on one dataset (inside a worker process).
    Each result is appended to the dataset's part file right away.
    """
    part_file = Path(parts_dir) / f"{info['dataset']}_{info['file']}.csv"

    done = set()
    if part_file.exists():
        done = set(pd.read_csv(part_file)["run_id"])

    todo = [
        exp for exp in EXPERIMENTS
        if f"{info['dataset']}|{info['file']}|{exp['model']}|{exp['learner']}|{exp['n_folds']}|{exp['n_rep']}" not in done
    ]
    if not todo:
        return f"{info['file']}: already done"

    df, y_col, d_col = load()
    experiment = DMLExperiment()

    # one BLAS / OpenMP thread per process, parallelism comes from the worker processes
    with threadpool_limits(limits=1):
        for exp in todo:
            run_id = f"{info['dataset']}|{info['file']}|{exp['model']}|{exp['learner']}|{exp['n_folds']}|{exp['n_rep']}"

            try:
                result = experiment.run(df, y_col, d_col, exp)
                result["bias"] = result["theta"] - info["true_ate"]
                result["covered"] = result["ci_lower"] <= info["true_ate"] <= result["ci_upper"]
                status, error = "success", None
            except Exception as e:
                # same columns as a successful run, so the CSV stays aligned
                result = dict.fromkeys(RESULT_COLUMNS)
                status, error = "error", str(e)

            row = {"run_id": run_id, **info, **exp, **result, "status": status, "error": error}

            pd.DataFrame([row]).to_csv(
                part_file, mode="a", header=not part_file.exists(), index=False,
            )

    return f"{info['file']}: {len(todo)} experiments"


def run_all(datasets, n_workers: int = N_WORKERS, parts_dir: str = PARTS_DIR):
    """
    Run all EXPERIMENTS on all datasets, n_workers datasets at a time.
    """
    Path(parts_dir).mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(run_dataset, info, load, parts_dir): info["file"] for info, load in datasets}
        for i, future in enumerate(as_completed(futures), start=1):
            try:
                print(f"[{i}/{len(futures)}] {future.result()}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(futures)}] {futures[future]}: failed ({e})", flush=True)


def merge_parts(output_file: str = OUTPUT_FILE, parts_dir: str = PARTS_DIR):
    """
    Merge all part files into one results CSV.
    """
    parts = sorted(Path(parts_dir).glob("*.csv"))
    if parts:
        pd.concat([pd.read_csv(part) for part in parts], ignore_index=True).to_csv(output_file, index=False)
        print(f"Merged {len(parts)} part files into {output_file}")


if __name__ == "__main__":
    run_all(lalonde_datasets())
    run_all(acic_datasets())
    merge_parts()

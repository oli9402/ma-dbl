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

ACIC_TRUE_ATE_DIR = "ressources/acic2019-ref/ACICDataChallenge2019"

# ACIC 2019 data: only the DGPs with continuous outcome, the first files_per_dgp files (up to 100) each.
ACIC = {
    "acic_high": {
        "dir": "data/01-Simulation/01-acic2019highDIM",
        "true_ate": "highDim_trueATE.csv",
        "prefix": "high",
        "dgps": range(1, 17),
        "files_per_dgp": 30,
    },
    "acic_low": {
        "dir": "data/01-Simulation/02_acic2019lowDIM",
        "true_ate": "lowDim_trueATE.csv",
        "prefix": "low",
        # 29-32: n = 5735, 37-40: n = 500, 57-64: n = 649
        "dgps": [*range(29, 33), *range(37, 41), *range(57, 65)],
        "files_per_dgp": 30,
    },
}

N_WORKERS = 4                  # parallel processes (Apple M3: 4 performance cores)

PARTS_DIR = "results/experiments/parts"
OUTPUT_FILE = "results/experiments/dml_results.csv"

RESULT_COLUMNS = [*MODEL_COLUMNS, "bias", "covered"]


def load_lalonde(control_file: str):
    loader = DataLoader(LALONDE_DIR)
    df = loader.load_lalonde(control_file=loader.data_dir / control_file, treatment_file=LALONDE_TREATED)
    return df, "RE78", "treatment"


def load_acic(data_dir: str, filename: str):
    # file endings differ (high1.CSV, high1601.csv), so the extension is matched case-insensitively
    loader = DataLoader(data_dir)
    file = next(file for file in loader.list_files(suffix=".csv") if file.stem == filename)
    return loader.load_file(file), "Y", "A"


def lalonde_datasets():
    """
    Yield one dataset per control file: NSW treated + that control group.
    The target is the experimental effect (NSW treated vs. NSW experimental control). It is the
    effect on the NSW treated, so IRM estimates the ATT here.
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
            "estimand": "ATT",
            "true_ate": experimental_ate,
        }
        yield info, partial(load_lalonde, control_file.name)


def acic_datasets(name: str):
    """
    Yield the first files_per_dgp files of every continuous-outcome DGP of one ACIC part
    (acic_high or acic_low). Each file already contains outcome Y, treatment A and covariates.
    """
    config = ACIC[name]
    true_ate = pd.read_csv(Path(ACIC_TRUE_ATE_DIR) / config["true_ate"])
    true_ate = true_ate[true_ate["DGPid"].isin(config["dgps"])]

    # sort files numerically (high1, high2, ...) and take the first n per DGP
    true_ate["file_number"] = true_ate["filename"].str.replace(config["prefix"], "").astype(int)
    true_ate = true_ate.sort_values("file_number").groupby("DGPid").head(config["files_per_dgp"])

    for row in true_ate.itertuples():
        info = {
            "dataset": name,
            "file": row.filename,
            "dgp": row.DGPid,
            "estimand": "ATE",
            "true_ate": row.trueATE,
        }
        yield info, partial(load_acic, config["dir"], row.filename)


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
                result = experiment.run(df, y_col, d_col, {**exp, "estimand": info["estimand"]})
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
    run_all(acic_datasets("acic_high"))
    run_all(acic_datasets("acic_low"))
    merge_parts()

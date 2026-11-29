"""
ACIC 2019 simulation study, one DGP per worker process:

    Step 0:    tune XGBoost on 5 random datasets of the DGP (2 samplers x 4 nuisances)
    Steps 1-2: DML with the tuned hyperparameters on all 100 datasets of the DGP

Each DGP writes one tuning file (JSON) and one results file (CSV). Finished DGPs are skipped,
so an interrupted run can simply be restarted.

Run from the repository root:
    python -m src.run_experiments
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.dataloader_simple import ACIC_DGPS, acic_files, load_acic
from src.models.models import EXPERIMENTS, NUISANCES, OPTUNA_SAMPLERS, SEED, DMLExperiment, tune_shared
from src.path import RESULTS_EXPERIMENTS

OUT_DIR = RESULTS_EXPERIMENTS / "tuned_per_dgp"

# DGPs with continuous outcome. The large low-dim DGPs (29-32, n = 5735) come first,
# so they do not finish last while the other workers are idle.
DGPS = [(setting, dgp) for setting, ids in ACIC_DGPS.items() for dgp in ids]


def tune_dgp(setting: str, dgp: int, files: pd.DataFrame) -> dict:
    """Step 0: tuned hyperparameters of one DGP, learner -> nuisance -> hyperparameters."""
    path = OUT_DIR / f"tuning_{setting}_dgp{dgp}.json"
    if path.exists():
        return json.loads(path.read_text())

    tuning_files = sorted(np.random.default_rng([SEED, dgp]).choice(files["filename"].to_numpy(), 5, replace=False))
    datasets = []
    for filename in tuning_files:
        df = load_acic(setting, filename)
        datasets.append((df.drop(columns=["Y", "A"]).to_numpy(dtype=float), df["Y"].to_numpy(), df["A"].to_numpy()))

    tuning = {"files": [str(f) for f in tuning_files]}
    for learner in OPTUNA_SAMPLERS:
        tuning[learner] = {key: tune_shared(datasets, key, learner) for key in NUISANCES}

    path.write_text(json.dumps(tuning))
    return tuning


def run_dgp(setting: str, dgp: int) -> str:
    """Steps 0-2 for one DGP (inside a worker process)."""
    out_file = OUT_DIR / f"results_{setting}_dgp{dgp}.csv"
    if out_file.exists():
        return f"{setting} DGP {dgp}: already done"

    files = acic_files(setting, dgp)
    rows = []
    # one BLAS / OpenMP thread per process, the parallelism comes from the worker processes
    with threadpool_limits(limits=1):
        tuning = tune_dgp(setting, dgp, files)
        tuned = {learner: {key: tuning[learner][key]["best_params"] for key in NUISANCES} for learner in OPTUNA_SAMPLERS}

        for row in files.itertuples():
            df = load_acic(setting, row.filename)
            experiment = DMLExperiment()
            for exp in EXPERIMENTS:
                info = {"setting": setting, "dgp": dgp, "file": row.filename, "true_ate": row.trueATE, **exp}
                try:
                    result = experiment.run(df, "Y", "A", {**exp, "estimand": "ATE", "tuned": tuned})
                    result["bias"] = result["theta"] - row.trueATE
                    result["covered"] = result["ci_lower"] <= row.trueATE <= result["ci_upper"]
                    rows.append({**info, **result, "error": None})
                except Exception as e:
                    rows.append({**info, "error": str(e)})

    pd.DataFrame(rows).to_csv(out_file, index=False)
    return f"{setting} DGP {dgp}: {len(rows)} estimations"


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for message in pool.map(run_dgp, *zip(*DGPS)):
            print(message, flush=True)

    results = pd.concat([pd.read_csv(f) for f in sorted(OUT_DIR.glob("results_*.csv"))], ignore_index=True)
    results.to_csv(RESULTS_EXPERIMENTS / "dml_results_tuned_per_dgp.csv", index=False)

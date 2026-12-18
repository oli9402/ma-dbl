# Master Thesis: Leveraging Double Machine Learning For Robust Decision-Making


---



# Project structure and Python scripts

The code does two things:

1. **ACIC 2019 simulation study**: DML (IRM and PLR) with lasso, XGBoost (random search or Bayesian tuning) and stacking, compared with classical estimators on 32 data-generating processes (DGPs).
2. **Case study**: a replication of Nachtigall et al. (2024) on climate policy (CAPMF) and greenhouse-gas emissions, with a TWFE regression and a DML panel extension (PLPR).

All scripts are run **from the repository root** as modules, e.g. `python -m src.run_experiments`.

---

## 1. Folder structure

```
hslu-ma-dml/
├── src/                         ← all Python source code
│   ├── path.py                  ← central paths (ROOT, DATA_*, RESULTS_*)
│   ├── run_experiments.py       ← ACIC: DML study (tuning + estimation)
│   ├── run_baselines.py         ← ACIC: diff-in-means, OLS, IPW
│   ├── eda.py                   ← descriptive numbers for chapters 6 and 7
│   ├── data/
│   │   ├── dataloader_simple.py ← ACIC loading + diagnostics (in use)
│   │   └── dataloader.py        ← older DataLoader class (legacy)
│   ├── models/
│   │   └── models.py            ← learners, Optuna tuning, DMLExperiment
│   └── case_study/
│       ├── data/
│       │   └── nachtigall_replication_data.py  ← builds the country-year panel
│       └── models/
│           ├── twfe_model.py    ← TWFE replication (pyfixest)
│           └── plpr_model.py    ← DML extension (DoubleMLPLPR)
│
├── data/
│   ├── 01-Simulation/           ← ACIC 2019 high-dim and low-dim CSVs
│   └── 02-Case Study/           ← 01-WDI, 02-CAPMF, 03-PRIMAP, nachtigall_panel.csv
│
├── results/
│   ├── experiments/             ← DML and baseline results (+ per-DGP parts, tuning JSONs)
│   ├── diagnostics/             ← ACIC data diagnostics and DGP descriptions
│   ├── eda/                     ← eda.csv
│   └── case_study/              ← PLPR results and tuned parameters
│
├── notebooks/
│   ├── results/                 ← result notebooks + report_utils.py (tables and plots)
│   ├── acic/figures/            ← ACIC figures for the thesis
│   ├── case_study/figures/      ← case study figures
│   ├── data-exploration/        ← scratchpad notebook
│   └── tests/                   ← first test run notebook
│
├── MasterThesis_DML/            ← LaTeX thesis (Body/, Head/, tables/, figures/)
├── PreliminaryStudy_DML/        ← LaTeX preliminary study
├── ressources/                  ← ACIC reference files (true ATEs), books, sketches
├── documentation/
├── requirements.txt
└── Makefile
```

---

## 2. How the scripts depend on each other

Arrows mean "imports from".

```mermaid
flowchart TD
    path["src/path.py<br/>central paths"]

    subgraph ACIC["ACIC 2019 simulation"]
        models["models/models.py<br/>LEARNERS, tuning, DMLExperiment"]
        loader["data/dataloader_simple.py<br/>ACIC_DGPS, acic_files, load_acic"]
        exp["run_experiments.py"]
        base["run_baselines.py"]
    end

    subgraph CASE["Case study"]
        panel["case_study/data/<br/>nachtigall_replication_data.py"]
        twfe["case_study/models/twfe_model.py"]
        plpr["case_study/models/plpr_model.py"]
    end

    eda["eda.py"]

    loader --> models
    loader --> path
    exp --> loader
    exp --> models
    exp --> path
    base --> loader
    base --> models
    base --> path
    eda --> loader
    eda --> path
    panel --> path
    twfe --> path
    plpr --> path
```

---

## 3. Data flow (pipeline)

```mermaid
flowchart LR
    subgraph IN["data/"]
        acic[("01-Simulation<br/>ACIC CSVs")]
        key[("ressources/acic2019-ref<br/>true ATEs")]
        raw[("02-Case Study<br/>CAPMF, PRIMAP, WDI")]
    end

    acic --> exp["run_experiments.py"]
    key --> exp
    acic --> base["run_baselines.py"]
    key --> base
    exp -- "tuning JSONs" --> base

    exp --> r1[("results/experiments/<br/>dml_results_tuned_per_dgp.csv")]
    base --> r2[("results/experiments/<br/>baseline_results.csv")]
    r2 --> eda["eda.py"]
    acic --> eda
    eda --> r3[("results/eda/eda.csv")]

    raw --> build["nachtigall_replication_data.py"]
    build --> pan[("nachtigall_panel.csv")]
    pan --> twfe["twfe_model.py"]
    pan --> plpr["plpr_model.py"]
    pan --> eda
    plpr --> r4[("results/case_study/<br/>plpr_results.csv")]

    r1 --> nb["notebooks/results/*.ipynb<br/>+ report_utils.py"]
    r4 --> nb
    nb --> thesis["MasterThesis_DML<br/>figures + tables"]
```

**Run order**

| Step | Command | Writes |
|---|---|---|
| 1 | `python -m src.run_experiments` | `results/experiments/tuned_per_dgp/`, `dml_results_tuned_per_dgp.csv` |
| 2 | `python -m src.run_baselines` | `results/experiments/baselines/`, `baseline_results.csv` |
| 3 | `python -m src.case_study.data.nachtigall_replication_data` | `data/02-Case Study/nachtigall_panel.csv` |
| 4 | `python -m src.case_study.models.twfe_model` | console output only |
| 5 | `python -m src.case_study.models.plpr_model` | `results/case_study/plpr_results.csv`, `plpr_tuned_params.json` |
| 6 | `python -m src.eda` | `results/eda/eda.csv` + console statistics |

Step 2 needs step 1 (tuned XGBoost propensity parameters; it falls back to defaults if they are missing). Step 6 needs steps 2 and 3.

---

## 4. The scripts one by one

### `src/path.py`
Defines every project path once (`ROOT`, `DATA_SIMULATION`, `DATA_CASE_STUDY`, `RESULTS_EXPERIMENTS`, `THESIS_TABLES`, …). Other files import from here and never hard-code paths.

### `src/data/dataloader_simple.py`
Loads the ACIC data and computes diagnostics.
- `ACIC_DGPS`: the 32 DGPs with a continuous outcome (16 low-dim, 16 high-dim), each with 100 datasets.
- `acic_files(setting, dgp)`: the 100 file names of one DGP and their true ATE.
- `load_acic(setting, file)`: one dataset with `Y`, `A` and the covariates.
- `diagnose(df)`: sample size, treatment share, covariate balance (SMD) and overlap (cross-fitted propensity score, ESS).
- Run directly, it writes `results/diagnostics/acic_diagnostics_simple.csv`.

### `src/data/dataloader.py` (legacy)
The older `DataLoader` class with the same kinds of diagnostics. Nothing in `src/` imports it any more; `dataloader_simple.py` replaced it.

### `src/models/models.py`
The core of the DML study.
- `LEARNERS`: pairs of an outcome model and a treatment model: `linear`, `lasso`, `xgboost_random`, `xgboost_bayes`.
- `OPTUNA_SAMPLERS`: random search compared with TPE (Bayesian), 50 trials and 5-fold CV each.
- `STACKS`: short stacking of linear, lasso and XGBoost-Bayes.
- `tune_shared(...)`: tunes one nuisance (`ml_g0`, `ml_g1`, `ml_l`, `ml_m`) across several datasets at once.
- `EXPERIMENTS`: the grid of {IRM, PLR} × {lasso, XGB random, XGB Bayes, stacking}, with 5 folds.
- `DMLExperiment.run(...)`: builds the DoubleML model, fits it and returns θ, SE, CI, nuisance losses, overlap, runtime and stack weights.

```mermaid
flowchart LR
    d["dataset<br/>Y, A, X"] --> m{"model"}
    m -->|IRM| irm["g0, g1, m"]
    m -->|PLR| plr["l, m"]
    irm --> L{"learner"}
    plr --> L
    L --> la["lasso"]
    L --> xr["XGB random"]
    L --> xb["XGB Bayes"]
    L --> st["stacking<br/>linear + lasso + XGB"]
    la & xr & xb & st --> cf["5-fold cross-fitting"] --> out["θ, SE, CI,<br/>losses, overlap"]
```

### `src/run_experiments.py`
The ACIC DML study, one DGP per worker process (4 in parallel):
- **Step 0**: tune XGBoost on 5 random datasets of the DGP (2 samplers × 4 nuisances), saved to `tuning_<setting>_dgp<id>.json`.
- **Steps 1–2**: run every experiment in `EXPERIMENTS` on all 100 datasets using the tuned parameters, and record bias and coverage.
- Writes one CSV per DGP and merges them into `dml_results_tuned_per_dgp.csv`. DGPs that are already done are skipped, so an interrupted run can be restarted.

### `src/run_baselines.py`
Non-DML comparison estimators (research question 2) on the same datasets:
- `diff_means`: difference in means with no adjustment.
- `ols`: Y on A and X with HC1 standard errors.
- `ipw`: Hájek IPW with an out-of-fold propensity (lasso or tuned XGBoost), trimmed at [0.01, 0.99] like DoubleML.

Writes `results/experiments/baselines/*.csv` and merges them into `baseline_results.csv`.

### `src/eda.py`
Descriptive numbers for the thesis chapters.
- `acic_eda_table()`: one row per ACIC dataset (n, p, share treated, outcome SD and skew, SMD, missing values, overlap taken from the IPW-lasso baseline), written to `results/eda/eda.csv`.
- `case_summary()`: between and within variation of the panel variables, and the share of missing CAPMF scores per year.

### `src/case_study/data/nachtigall_replication_data.py`
Builds the country × year panel (48 countries, 2001–2021):
- downloads World Bank WDI/WGI controls through the API,
- loads the CAPMF policy stringency (56 instruments, lagged by one year and standardised),
- loads PRIMAP emissions (log GHG, log CO₂),
- computes log GDP, its square, the HP-filter cycle, log population, imports, services and rule of law.

Output: `data/02-Case Study/nachtigall_panel.csv`.

### `src/case_study/models/twfe_model.py`
Replicates the original two-way fixed effects regression: `log_ghg ~ capmf_lag + controls | ISO + year`, with SEs clustered by country and year. It prints θ next to the published benchmark (−0.120, SE 0.034, N = 993).

### `src/case_study/models/plpr_model.py`
The DML extension using `DoubleMLPLPR` (Clarke & Polselli):
- three ways of removing the fixed effects: `fd_exact`, `wg_approx` and `cre_general`,
- learners: linear, lasso, XGBoost (Optuna TPE, with GroupKFold by country), and short stacking,
- 10 folds split by country, 10 repetitions, SEs clustered by country.

Writes `results/case_study/plpr_results.csv` and `plpr_tuned_params.json`.

### `notebooks/results/report_utils.py`
Shared helpers for the result notebooks: plot style and colours, `load_results`, summary and per-DGP tables, bias boxplots, coverage plots, heatmaps, stack weights, runtime, tuned parameters and forest plots.

---

## 5. Notebooks

| Notebook | Content |
|---|---|
| `notebooks/results/02_acic_high_dim_results.ipynb` | DML results, high-dimensional ACIC |
| `notebooks/results/03_acic_low_dim_results.ipynb` | DML results, low-dimensional ACIC |
| `notebooks/results/04_case_study_results.ipynb` | Case study results |
| `notebooks/data-exploration/case-study-scratchpad.ipynb` | Exploration scratchpad |
| `notebooks/tests/first-test-run.ipynb` | First test run |

> **Note:** `report_utils.load_results` still reads the older `results/experiments/dml_results.csv` (it filters on the `dataset`/`status` columns), not `dml_results_tuned_per_dgp.csv`. `04_case_study_results.ipynb` imports `stechemesser_replication_data` and `dynamic_effects`, and neither module exists in `src/case_study/` any more.

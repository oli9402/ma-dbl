# Master Thesis: Leveraging Double Machine Learning For Robust Decision-Making

---

# Project structure and Python scripts

The code does two things:

1. **ACIC 2019 simulation study**: DML (IRM and PLR) with lasso, XGBoost (random search or Bayesian tuning) and short stacking, compared with OLS and IPW on 32 data-generating processes (DGPs).
2. **Case study**: a replication of Nachtigall et al. (2024) on climate policy (CAPMF) and greenhouse-gas emissions, with a TWFE regression and a DML panel extension (PLPR).

All scripts are run **from the repository root** as modules, e.g. `python -m src.run_experiments`. The notebooks are run from their own folder.

---

## 1. Folder structure

```
hslu-ma-dml/
├── src/                         ← all Python source code
│   ├── path.py                  ← central paths (ROOT, DATA_*, RESULTS_*, THESIS_*)
│   ├── run_experiments.py       ← ACIC: DML study (tuning + estimation)
│   ├── run_baselines.py         ← ACIC: OLS and IPW (and difference in means, not used in the thesis)
│   ├── eda.py                   ← descriptive numbers for chapters 6 and 7
│   ├── data/
│   │   └── dataloader_simple.py ← ACIC loading + diagnostics
│   ├── models/
│   │   └── models.py            ← learners, Optuna tuning, DMLExperiment
│   └── case_study/
│       ├── data/
│       │   └── nachtigall_replication_data.py  ← builds the country-year panel
│       └── models/
│           ├── twfe_model.py    ← TWFE replication (pyfixest)
│           └── plpr_model.py    ← DML extension (DoubleMLPLPR)
│
├── notebooks/
│   ├── acic/figures/            ← figures.ipynb and tables.ipynb: ACIC figures and tables of the thesis
│   ├── case_study/figures/      ← figures.ipynb and tables.ipynb: case study figures and tables
│   └── data-exploration/        ← scratchpad notebook
│
├── data/                        ← not version controlled
│   ├── 01-Simulation/           ← ACIC 2019 high-dim and low-dim CSVs
│   └── 02-Case Study/           ← 01-WDI, 02-CAPMF, 03-PRIMAP, nachtigall_panel.csv
│
├── results/
│   ├── experiments/             ← dml_results_tuned_per_dgp.csv, baseline_results.csv,
│   │                               tuned_per_dgp/ (per-DGP results + tuning JSONs), baselines/, run logs
│   ├── diagnostics/             ← acic_var_y.csv, acic_var_d.csv (Var(Y), Var(D) per dataset, for R²)
│   ├── eda/                     ← eda.csv (ACIC), eda_case_study.csv (panel)
│   └── case_study/              ← plpr_results.csv, plpr_tuned_params.json, run log
│
├── MasterThesis_DML/            ← LaTeX thesis (Body/, Head/, Appendix/, tables/, figures/)
├── PreliminaryStudy_DML/        ← LaTeX preliminary study
├── documentation/               ← preliminary study material
├── ressources/                  ← ACIC reference files (true ATEs, DGP classification), declaration
│                                   and AI statement PDFs, books, sketches (not version controlled)
├── requirements.txt
└── PROJECT_STRUCTURE.md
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
    subgraph IN["data/ and ressources/"]
        acic[("01-Simulation<br/>ACIC CSVs")]
        key[("ressources/acic2019-ref<br/>true ATEs, DGP classification")]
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
    eda --> r3[("results/eda/")]

    raw --> build["nachtigall_replication_data.py"]
    build --> pan[("nachtigall_panel.csv")]
    pan --> twfe["twfe_model.py"]
    pan --> plpr["plpr_model.py"]
    pan --> eda
    plpr --> r4[("results/case_study/<br/>plpr_results.csv")]

    r1 --> nb1["notebooks/acic/figures/<br/>figures.ipynb, tables.ipynb"]
    r2 --> nb1
    r3 --> nb1
    key --> nb1
    r3 --> nb2["notebooks/case_study/figures/<br/>figures.ipynb, tables.ipynb"]
    r4 --> nb2
    twfe --> nb2
    pan --> nb2
    nb1 --> thesis["MasterThesis_DML<br/>figures/ + tables/"]
    nb2 --> thesis
```

**Run order**

| Step | Command | Writes |
|---|---|---|
| 1 | `python -m src.run_experiments` | `results/experiments/tuned_per_dgp/`, `dml_results_tuned_per_dgp.csv` |
| 2 | `python -m src.run_baselines` | `results/experiments/baselines/`, `baseline_results.csv` |
| 3 | `python -m src.case_study.data.nachtigall_replication_data` | `data/02-Case Study/nachtigall_panel.csv` |
| 4 | `python -m src.case_study.models.twfe_model` | console output only |
| 5 | `python -m src.case_study.models.plpr_model` | `results/case_study/plpr_results.csv`, `plpr_tuned_params.json` |
| 6 | `python -m src.eda` | `results/eda/eda.csv`, `results/eda/eda_case_study.csv` |
| 7 | the four notebooks in `notebooks/acic/figures/` and `notebooks/case_study/figures/` with `SAVE = True` | `MasterThesis_DML/figures/`, `MasterThesis_DML/tables/` |

Step 2 needs step 1 (tuned XGBoost propensity parameters). Step 6 needs steps 2 and 3. Step 7 needs all previous steps.

---

## 4. Tables and figures of the thesis

### Tables (`MasterThesis_DML/tables/`)

| File | Generated by |
|---|---|
| `acic_descriptives.tex` | `notebooks/acic/figures/tables.ipynb` |
| `acic_dgp_description.tex` | `notebooks/acic/figures/tables.ipynb` |
| `results_acic_main.tex` | `notebooks/acic/figures/tables.ipynb` |
| `results_tuning.tex` | `notebooks/acic/figures/tables.ipynb` |
| `results_nuisance.tex` | `notebooks/acic/figures/tables.ipynb` |
| `results_acic_high_full.tex` | `notebooks/acic/figures/tables.ipynb` |
| `results_acic_high_learners.tex` | `notebooks/acic/figures/tables.ipynb` |
| `case_descriptives.tex` | `notebooks/case_study/figures/tables.ipynb` |
| `case_results.tex` | `notebooks/case_study/figures/tables.ipynb` |
| `study_settings.tex`, `ml_models.tex`, `nuisance_tuning.tex`, `search_space.tex`, `darcangelo_data.tex`, `data_sources.tex` | written by hand (design and data description) |

### Figures (`MasterThesis_DML/figures/`)

| File | Generated by |
|---|---|
| `acic_within_dgp_rho.pdf`, `acic_within_dgp_rho_ci.pdf`, `acic_within_dgp_rho_ci_low_models.pdf` | `notebooks/acic/figures/figures.ipynb` |
| `acic_loss_rows_high.pdf`, `acic_loss_rows_high_misspec.pdf`, `acic_loss_rows_low.pdf` | `notebooks/acic/figures/figures.ipynb` |
| `acic_per_dgp_high.pdf`, `acic_per_dgp_low.pdf` | `notebooks/acic/figures/figures.ipynb` |
| `acic_dml_vs_ols.pdf` | `notebooks/acic/figures/figures.ipynb` |
| `case_trends.pdf`, `case_long_changes.pdf` | `notebooks/case_study/figures/figures.ipynb` |
| `acic_flow.tex`, `crossfitting.tex` | TikZ diagrams written by hand |

---

## 5. The scripts one by one

### `src/path.py`
Defines every project path once (`ROOT`, `DATA_SIMULATION`, `DATA_CASE_STUDY`, `RESULTS_EXPERIMENTS`, `THESIS_TABLES`, …). Other files import from here and never hard-code paths.

### `src/data/dataloader_simple.py`
Loads the ACIC data and computes diagnostics.
- `ACIC_DGPS`: the 32 DGPs with a continuous outcome (16 low-dim, 16 high-dim), each with 100 datasets.
- `acic_files(setting, dgp)`: the 100 file names of one DGP and their true ATE.
- `load_acic(setting, file)`: one dataset with `Y`, `A` and the covariates.
- `diagnose(df)`: sample size, treatment share, covariate balance (SMD) and overlap (cross-fitted propensity score).

### `src/models/models.py`
The core of the DML study.
- `LEARNERS`: pairs of an outcome model and a treatment model: `linear`, `lasso`, `xgboost_random`, `xgboost_bayes`.
- `OPTUNA_SAMPLERS`: random search compared with TPE (Bayesian), 50 trials and 5-fold CV each.
- `STACKS`: short stacking of linear, lasso and XGBoost-Bayes.
- `tune_shared(...)`: tunes one nuisance (`ml_g0`, `ml_g1`, `ml_l`, `ml_m`) across several datasets at once.
- `EXPERIMENTS`: the grid of {IRM, PLR} × {lasso, XGB random, XGB Bayes, stacking}, with 5 folds.
- `DMLExperiment.run(...)`: builds the DoubleML model with the tuned hyperparameters of the DGP, fits it and returns θ, SE, CI, nuisance losses, overlap, runtime and stack weights.

### `src/run_experiments.py`
The ACIC DML study, one DGP per worker process (4 in parallel):
- **Step 0**: tune XGBoost on 5 random datasets of the DGP (2 samplers × 4 nuisances), saved to `tuning_<setting>_dgp<id>.json`.
- **Steps 1–2**: run every experiment in `EXPERIMENTS` on all 100 datasets using the tuned parameters, and record bias and coverage.
- Writes one CSV per DGP and merges them into `dml_results_tuned_per_dgp.csv`. DGPs that are already done are skipped, so an interrupted run can be restarted.

### `src/run_baselines.py`
Non-DML comparison estimators (research question 2) on the same datasets:
- `ols`: Y on A and X with HC1 standard errors.
- `ipw`: Hájek IPW with an out-of-fold propensity (lasso or tuned XGBoost), trimmed at [0.01, 0.99] like DoubleML.
- `diff_means`: difference in means; still computed, but not reported in the thesis.

Writes `results/experiments/baselines/*.csv` and merges them into `baseline_results.csv`.

### `src/eda.py`
Descriptive numbers for the thesis chapters.
- `acic_eda_table()`: one row per ACIC dataset (n, p, share treated, outcome SD and skew, SMD, missing values, overlap taken from the IPW-lasso baseline), written to `results/eda/eda.csv`.
- `case_summary()`: between and within variation of the panel variables, written to `results/eda/eda_case_study.csv`, and the share of missing CAPMF scores per year.

### `src/case_study/data/nachtigall_replication_data.py`
Builds the country × year panel (47 countries, 2001–2021, N = 987):
- downloads World Bank WDI/WGI controls through the API,
- loads the CAPMF policy stringency (56 instruments, lagged by one year and standardized),
- loads PRIMAP emissions (log GHG, log CO₂),
- computes log GDP, its square, the HP-filter cycle, log population, imports, services and rule of law.

Excluded: the EU aggregate, Peru and Romania (no World Bank controls), Brazil and the United States (no CAPMF instrument scores, index zero in all years).

Output: `data/02-Case Study/nachtigall_panel.csv`.

### `src/case_study/models/twfe_model.py`
Replicates the original two-way fixed effects regression: `log_ghg ~ capmf_lag + controls | ISO + year`, with SEs clustered by country and year. It prints θ next to the published benchmark (−0.120, SE 0.034, N = 993). Also used by `notebooks/case_study/figures/tables.ipynb`.

### `src/case_study/models/plpr_model.py`
The DML extension using `DoubleMLPLPR` (Clarke & Polselli):
- three ways of removing the fixed effects: `fd_exact`, `wg_approx` and `cre_general`,
- learners: linear, lasso, XGBoost (Optuna TPE, with GroupKFold by country), and short stacking,
- 10 folds split by country, 10 repetitions, SEs clustered by country.

Writes `results/case_study/plpr_results.csv` and `plpr_tuned_params.json`.

---

## 6. Notebooks

| Notebook | Content |
|---|---|
| `notebooks/acic/figures/figures.ipynb` | ACIC figures of the thesis |
| `notebooks/acic/figures/tables.ipynb` | ACIC tables of the thesis |
| `notebooks/case_study/figures/figures.ipynb` | Case study figures of the thesis |
| `notebooks/case_study/figures/tables.ipynb` | Case study tables of the thesis |
| `notebooks/data-exploration/case-study-scratchpad.ipynb` | Exploration scratchpad |

The figure and table notebooks only write to `MasterThesis_DML/` when `SAVE = True`.

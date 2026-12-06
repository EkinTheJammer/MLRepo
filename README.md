# Li-ion Battery SOH Estimation with Machine Learning (MATLAB)

COMP466 / ISE466 · Fall 2026 · Kadir Tekdurmaz, Ekin Deniz Özcan

Estimate the **state of health (SOH)** of a Li-ion cell from only the **first 5 minutes** of a discharge,
and test it on a cell the models have **never seen** (NASA PCoE B0018).
Everything is written in plain MATLAB: data loading, features, Linear Regression,
SVR (own SMO solver), Random Forest (own CART trees), grid search and evaluation.
**No toolboxes are needed.** The code also runs in GNU Octave.

## Run

1. Open this folder in MATLAB.
2. Type `main` in the Command Window: the full experiment. It prints the results and writes them to
   `results/` and `figures/`. A full run takes a few minutes (most of it is the Random Forest grid search).
3. Type `demo` for the animated simulation (about 1 minute):
   * **Part 1, how the model learns:** Random Forest trees are added one by one and the estimate for the
     unseen cell B0018 moves towards the measured SOH while the error drops.
   * **Part 2, live estimation:** the trained model reads only the first 5 minutes of each discharge of B0018
     and estimates its SOH cycle by cycle, like a battery monitor.
   Set `SPEED = 3` at the top of `demo.m` for a faster run, `SAVE_GIF = true` to save it as GIF.

## Method

| Step | What we do |
|---|---|
| Data | NASA PCoE Battery Data Set, cells B0005, B0006, B0007, B0018 (2 A constant-current discharge, 24 °C) |
| Filter | Keep discharge records with a valid capacity, increasing time, a 2 A load step and a full 5-min window. Same rule for every cell (all 636 cycles pass) |
| Window | First 300 s after the load step starts (\|I\| > 0.5 A) |
| Features | mean voltage, voltage drop, voltage slope (least squares), mean current, temperature rise |
| Target | SOH (%) = 100 × capacity / 2.0 Ah (rated). Capacity and total discharge time are **not** inputs |
| Split | Train B0005 + B0006 · Validation B0007 · Test B0018. All cycles of a cell stay in one split |
| Models | Mean baseline, Linear Regression, SVR (RBF), Random Forest |
| Tuning | Grid search (SVR 60, RF 36 settings), best validation RMSE on B0007. Scaling is fit on training rows only |
| Final test | Refit on B0005–B0007 with the chosen settings, evaluate **once** on B0018 |

## Results (held-out cell B0018, 132 cycles)

| Model | MAE (pp) | RMSE (pp) | R² |
|---|---|---|---|
| Baseline (mean) | 7.03 | 7.86 | −0.04 |
| Linear Regression | 7.55 | 8.03 | −0.08 |
| SVR (RBF) | 3.94 | 4.18 | 0.71 |
| **Random Forest** | **3.23** | **3.46** | **0.80** |

pp = percentage points of SOH. Chosen settings: SVR C = 10, γ = 0.01, ε = 0.1;
RF 300 trees, max depth 4, min leaf 10, √d features per split.

* Random Forest cuts the baseline error by 56 % on the unseen cell.
* All models follow the ageing trend (correlation 0.96–0.99) but **overestimate** B0018's SOH by 3–7 pp.
  B0018 heats up less in the first 5 min than the training cells, and temperature rise is a strong input.
* Linear Regression does well on B0007 (RMSE 4.1) but fails on B0018: a linear map does not transfer across cells.

Post-hoc checks (not used for model selection; `results/supp_*.csv`):

* **Leave-one-cell-out**: Random Forest RMSE 1.6–4.1 pp on every cell, the only model stable on all four.
* **Without mean current** (it acts as a cell ID: B0007 ≈ 1.99 A, others ≈ 2.01 A): SVR improves to 2.73 pp, RF stays about the same (3.49 pp).
* **Extra cells, final models unchanged** (`results/supp_extra_cells.csv`):

  | Cell | Conditions | SVR RMSE (pp) | RF RMSE (pp) |
  |---|---|---|---|
  | B0036 | 2 A, 24 °C (same as training), 197 cycles | 3.33 | 4.43 |
  | B0055 | 2 A, 4 °C (cold), SOH 40–66 % | 13.35 | 13.21 |
  | B0056 | 2 A, 4 °C (cold), SOH 39–67 % | 14.44 | 9.63 |

  The method transfers to a second unseen cell at the same conditions, but not to cold cells it was never trained on.
* **Learning curves** (`results/learning_curve_*.csv`): RF error on B0018 drops from 7.90 pp with 1 tree to 3.46 pp
  with 300 trees, and from 7.88 to 3.46 pp as the training set grows from 16 to 504 cycles.

## Correctness check

The MATLAB models were compared with scikit-learn (Python) on the same features:
Linear Regression and SVR predictions agree within 0.001 percentage points, and the features agree to 1e-10.
Random Forest uses its own random numbers (Park–Miller generator), so it is not identical to scikit-learn,
but it gives the same result in MATLAB and Octave on every run.

## Files

```
main.m                   the whole experiment, run this
demo.m                   animated simulation for the presentation
src/load_cell.m          read one .mat file, keep discharge records
src/check_cycle.m        filtering rule (same for every cell)
src/extract_features.m   5-min window, five features, SOH target
src/model_fit.m          scaler, baseline, linear regression, dispatch
src/model_predict.m      predictions for all models
src/svr_fit.m            epsilon-SVR, RBF kernel, SMO solver (libsvm formulation)
src/svr_predict.m
src/rf_fit.m             Random Forest: bootstrap + CART regression trees
src/rf_predict.m
src/make_grids.m         hyper-parameter grids
src/run_experiment.m     tune on B0007, refit, test once on B0018
src/make_figures.m       plots
src/build_dataset.m      load + filter + features for a list of cells
src/show_frame.m, onoff.m  helpers for demo.m
data/                    NASA .mat files (B0005/06/07/18 main study; B0036/55/56 extra test)
results/                 metrics, predictions, tuning tables, octave_run_log.txt (reference run)
figures/                 plots (made by make_figures.m)
presentation/            final slides
```

## Limitations

Trained on three cells at one temperature (24 °C) and one discharge current (2 A); the extra test shows the
models fail at 4 °C. Cells end at different cut-off voltages. B0036 contains two unusual cycles
(1.00 Ah and 2.44 Ah capacity) that are kept, because the same filtering rule is used for every cell.

## Data source

B. Saha and K. Goebel (2007). *Battery Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

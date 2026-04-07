# Repository Knowledge: qca-scikit-learn-standard-supervised-learning-workflow

## Overview
This repository implements four scikit-learn experiments from the DataCamp Scikit-Learn Cheat Sheet:
- exp_1: KNN classification on Iris + LinearRegression on synthetic data
- exp_2: StandardScaler / Normalizer preprocessing + Pipeline
- exp_3: K-Means clustering + PCA on Iris (unsupervised)
- exp_4: 5-fold CV + GridSearchCV + classification report on Iris

## Key Design Decisions
- All scikit-learn APIs used directly (Context7 confirmed no custom implementation needed)
- `load_boston()` is deprecated; `make_regression()` used for regression experiment
- `n_init=10` set explicitly in KMeans to suppress FutureWarning in sklearn >= 1.2
- Preprocessing fit only on training data (no data leakage)
- Results saved to `results/RESULTS.md`; plots saved as PNG files in `results/`

## File Structure
- `src/exp{1-4}_*.py` — experiment implementations
- `tests/test_exp{1-4}_*.py` — pytest test suites
- `run_experiments.py` — main runner that executes all experiments and writes RESULTS.md
- `results/` — output directory for metrics and plots

## Testing Notes
- Tests use real sklearn APIs (no mocks)
- `tmp_path` pytest fixture used for integration tests that save files
- All accuracy thresholds validated against paper expected outcomes

## Dependencies
- scikit-learn >= 1.5.1
- numpy, pandas, matplotlib, seaborn, pytest

# Scikit-Learn Standard Supervised Learning Workflow

A complete implementation of the DataCamp Scikit-Learn Cheat Sheet experiments covering supervised learning, preprocessing, unsupervised learning, and model evaluation.

## Experiments

| ID | Title |
|----|-------|
| exp_1 | Supervised Learning: Classification (KNN) and Regression (LinearRegression) |
| exp_2 | Preprocessing Pipeline: StandardScaler, Normalizer, and Pipeline |
| exp_3 | Unsupervised Learning: K-Means Clustering and PCA |
| exp_4 | Model Evaluation: Cross-Validation and GridSearchCV |

## Project Structure

```
.
├── src/
│   ├── exp1_supervised_learning.py
│   ├── exp2_preprocessing.py
│   ├── exp3_unsupervised.py
│   └── exp4_model_evaluation.py
├── tests/
│   ├── test_exp1_supervised_learning.py
│   ├── test_exp2_preprocessing.py
│   ├── test_exp3_unsupervised.py
│   └── test_exp4_model_evaluation.py
├── results/
│   └── RESULTS.md
├── run_experiments.py
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run All Experiments

```bash
python run_experiments.py
```

Results and plots are saved to the `results/` directory.

## Run Tests

```bash
pytest tests/ -v
```

## Expected Results

- **Exp 1 Classification**: KNN accuracy ~96–98% on Iris test set
- **Exp 2 Preprocessing**: StandardScaler mean ≈ 0, std ≈ 1; Normalizer row norms ≈ 1.0
- **Exp 3 Clustering**: Silhouette score ~0.45–0.55; PCA explains ≥ 95% variance in 2 components
- **Exp 4 Tuning**: CV accuracy ~0.967 ± 0.025; GridSearch best score ≥ 0.967

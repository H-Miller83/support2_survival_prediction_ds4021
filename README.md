# Predicting Six-Month Survival in Seriously Ill Hospitalized Adults

**Group members:** Betanya Binyam, Ryan Colavita, Heath Miller

**Course:** DS 4021: Machine Learning

## Research Question
Can machine learning models predict 6-month survival among seriously ill
hospitalized adults using information available early in their hospital stay,
and can they match or exceed physicians' own prognoses?

## Data
SUPPORT2 dataset from the UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/880/support2).

- `Data/support2_train.csv`: 80% training set (7,284 patients)
- `Data/support2_reporting.csv`: 20% reporting set (1,821 patients), used only
  in `NOTEBOOKS/final_evaluation.ipynb`

The split is stratified on the outcome (`died_6m`, death within 180 days of
study entry) with `random_state=42`. See `NOTEBOOKS/data_split.ipynb`.
The modeling and evaluation notebooks use a separate seed (`SEED = 1234`) for the
cross-validation folds and model training.

## Repository Contents

### Section 1: Software and Platform
- **Platform:** Google Colab
- **Operating system:** Linux (Google Colab runtime)
- **Language:** Python 3.13, Jupyter notebooks
- **Packages:** pandas, numpy, scikit-learn, matplotlib, seaborn, PyTorch

### Section 2: Map of Documentation
```
├── README.md
├── final_report.pdf                            # 1–2 page final report
├── Data/
│   ├── support2_train.csv                      # 80% training set
│   └── support2_reporting.csv                  # 20% reporting set (final evaluation only)
├── NOTEBOOKS/
│   ├── data_split.ipynb                        # creates the 80/20 split
│   ├── descriptive_analysis.ipynb              # exploratory visualizations and summary statistics
│   ├── DS4021_Individual_Component.ipynb       # Student 1: logistic regression and SVM (Ryan Colavita)
│   ├── RandomForest_GradientBoosting_.ipynb    # Student 2: Random Forest and Gradient Boosting (Betanya Binyam)
│   ├── neural_network.ipynb                    # Student 3: PyTorch neural network (Heath Miller)
│   └── final_evaluation.ipynb                  # model comparison and final reporting-set evaluation
└── OUTPUT/
    ├── cv_results_logistic_elasticnet.csv      # per-fold CV metrics: logistic regression (Ridge)
    ├── cv_results_svm.csv                      # per-fold CV metrics: SVM
    ├── cv_results_random_forest.csv            # per-fold CV metrics: Random Forest
    ├── cv_results_gradient_boosting.csv        # per-fold CV metrics: Gradient Boosting
    └── cv_results_neural_network.csv           # per-fold CV metrics: neural network
```

### Section 3: Group Member Responsibilities

| Group Member | Assignment | Model(s) |
|---|---|---|
| Ryan Colavita | Student 1 | Penalized logistic regression (L2 / Ridge) and Support Vector Machine (RBF kernel) |
| Betanya Binyam | Student 2 | Bagging model (Random Forest) and boosting model (Gradient Boosting) |
| Heath Miller | Student 3 | Neural network implemented and trained in PyTorch |

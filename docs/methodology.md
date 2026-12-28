# Methodology

- **Data**: 30,000 synthetic loan applications, ~7% default (`scripts/generate_data.py`, seed 42). Labels are drawn from a logistic model of loan-to-income, late payments, utilisation, credit history, employment, housing and purpose, with one mild non-linear term.
- **Split**: 60/20/20 stratified train/validation/test. Preprocessing (scaling, one-hot) is fit on train only.
- **Imbalance handling**: Random Forest uses `class_weight="balanced_subsample"`; the MLP uses a positive-class weight in `BCEWithLogitsLoss`.
- **Threshold**: chosen on the validation set to maximise F1, then applied once to the test set.
- **Cross-validation**: 5-fold stratified CV PR-AUC on train+val (threshold-free).
- **Models**: RandomForest (300 trees, min leaf 5) vs PyTorch MLP (64-32, dropout 0.2, Adam, 25 epochs).

## Caveats
- The dataset is synthetic. Class separability is a generator parameter (`SHARPNESS`), so absolute scores say nothing about real credit data.
- Single seed; differences between the two models are small relative to CV standard deviation, so avoid over-reading the ranking.

# California Housing Price Prediction

An end-to-end regression project using the California Housing dataset and Scikit-learn. The project compares multiple regression algorithms, uses cross-validation, tunes a Random Forest model, evaluates performance on a held-out test set, and provides a Streamlit demonstration app.

> **Important dataset limitation:** The target is the historical median house value for California census block groups. It is not an individual property's current sale price or a live market valuation.

## Project workflow

1. Load and inspect the California Housing dataset.
2. Split data into training and held-out test sets.
3. Build preprocessing and model pipelines.
4. Compare Linear Regression, Decision Tree, Random Forest, Extra Trees, and Hist Gradient Boosting.
5. Evaluate models with five-fold cross-validation.
6. Tune Random Forest hyperparameters using training data only.
7. Evaluate the selected model once on the held-out test set.
8. Save the model and test predictions.
9. Run an interactive Streamlit app.

## Tech stack

- Python
- Pandas and NumPy
- Scikit-learn
- Joblib
- Streamlit

## Run locally

```bash
# 1. Clone this repository
git clone https://github.com/prasiddhpolara/house-price-prediction-ml.git
cd house-price-prediction-ml

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train, compare and tune models
python -m src.train

# 5. Launch the demo
streamlit run app.py
```

The first run may download the California Housing dataset through Scikit-learn.

## Evaluation

The training script reports:
- **MAE:** average absolute prediction error, in target units.
- **RMSE:** penalizes larger errors more strongly, in target units.
- **R²:** proportion of target variance explained by the model.
- **Cross-validation R²:** average validation performance across five training folds.

The target is measured in units of $100,000. For example, an MAE of 0.50 corresponds to an average absolute error of approximately $50,000.

Actual results are generated when you run the training script. Do not add performance claims to your portfolio until you have run the code and verified the generated reports.

## Repository structure

```text
.
├── app.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── pipeline.py
│   └── train.py
├── models/                 # created by training; model file is gitignored
├── reports/                # created by training; generated reports are gitignored
├── requirements.txt
├── .gitignore
└── README.md
```

## Responsible use and limitations

- The data represents historical census block-group statistics, not individual homes.
- Predictions reflect patterns in the dataset and may not generalize to current housing markets.
- The model should not be used for financial, lending, purchasing, or property valuation decisions.
- Model scores depend on the split, dataset version, and training environment.

## Future improvements

- Add residual plots and permutation feature importance.
- Add automated tests and continuous integration.
- Track experiments and compare tuned boosting models.
- Deploy the demonstration app.

## Author

PRASIDDH POLARA
GitHub: https://github.com/prasiddhpolara

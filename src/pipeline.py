from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

def build_preprocessor(scale_numeric=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(steps)
    return ColumnTransformer(
        transformers=[("numeric", numeric, slice(0, 8))],
        remainder="drop"
    )

def get_models():
    """Return comparable baseline models as complete sklearn pipelines."""
    return {
        "Linear Regression": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=True)),
            ("model", LinearRegression())
        ]),
        "Decision Tree": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", DecisionTreeRegressor(random_state=42, min_samples_leaf=5))
        ]),
        "Random Forest": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=300, random_state=42, n_jobs=-1, min_samples_leaf=2
            ))
        ]),
        "Extra Trees": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", ExtraTreesRegressor(
                n_estimators=300, random_state=42, n_jobs=-1, min_samples_leaf=2
            ))
        ]),
        "Hist Gradient Boosting": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", HistGradientBoostingRegressor(random_state=42))
        ]),
    }

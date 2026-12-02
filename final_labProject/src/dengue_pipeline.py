"""
Shared code for the Dengue project (Phase I cleaning + Phase II modelling).

Used by:
  * notebooks/Dengue_End_to_End_Phase1_Phase2.ipynb  (and its .py twin)
  * app/streamlit_app.py                              (deployment)

Everything here is deterministic and uses only scikit-learn / pandas / numpy,
so a saved model can be loaded anywhere these libraries are installed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42

# --------------------------------------------------------------------------
# Phase I constants (taken unchanged from the mid-term notebook)
# --------------------------------------------------------------------------
SPELLING_FIX = {"gazipur": "Gazipur", "Munsiganj": "Munshiganj",
                "Chadpur": "Chandpur", "Kishorganj": "Kishoreganj"}
TEMP_LOW, TEMP_HIGH = 99, 106          # analysis window chosen in Phase I

PAIN_COLS = ["headache_severity", "retro_orbital_pain", "muscle_pain", "joint_pain"]
SYMPTOM_COLS = ["early_nausea", "early_rash", "early_bleeding", "early_abdominal_pain",
                "early_fatigue", "early_appetite_loss", "early_chills", "early_diarrhea"]
EXPOSURE_COLS = ["household_dengue_exposure_14d", "stagnant_water", "area_type", "ever_dengue"]

# --------------------------------------------------------------------------
# Phase II feature definition. Only variables that belong to RQ1-RQ4 are used,
# so no new research question is introduced.
# --------------------------------------------------------------------------
RQ_GROUPS = {
    "RQ1 Fever duration & temperature": ["fever_days", "temp_f"],
    "RQ2 Early symptoms": SYMPTOM_COLS,
    "RQ3 Pain scores & vomiting": PAIN_COLS + ["vomiting_per_day"],
    "RQ4 Exposure factors": EXPOSURE_COLS,
}
NUMERIC_FEATURES = ["fever_days", "temp_f"] + PAIN_COLS + ["vomiting_per_day"]
BINARY_FEATURES = SYMPTOM_COLS                      # 0 = No, 1 = Yes
NOMINAL_FEATURES = ["household_dengue_exposure_14d", "stagnant_water",
                    "ever_dengue", "area_type"]      # text categories
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES

AREA_LABELS = {"City": "Urban", "Municipality": "Semi-urban", "Village": "Rural"}

FEATURE_LABELS = {
    "fever_days": "Fever duration (days)", "temp_f": "Maximum temperature (°F)",
    "headache_severity": "Headache (0-10)", "retro_orbital_pain": "Pain behind the eyes (0-10)",
    "muscle_pain": "Muscle pain (0-10)", "joint_pain": "Joint pain (0-10)",
    "vomiting_per_day": "Vomiting episodes per day",
    "early_nausea": "Nausea", "early_rash": "Rash", "early_bleeding": "Bleeding",
    "early_abdominal_pain": "Abdominal pain", "early_fatigue": "Fatigue / weakness",
    "early_appetite_loss": "Appetite loss", "early_chills": "Chills / shivering",
    "early_diarrhea": "Diarrhea",
    "household_dengue_exposure_14d": "Dengue case in household (14 days)",
    "stagnant_water": "Stagnant water nearby", "ever_dengue": "Previous dengue infection",
    "area_type": "Area type",
}


def english(label) -> str:
    """'Male (পুরুষ)' -> 'Male'."""
    return str(label).split("(")[0].strip()


# --------------------------------------------------------------------------
# Phase I: loading and cleaning
# --------------------------------------------------------------------------
def load_raw(path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Mid-term cleaning applied to a COPY (no rows removed)."""
    df = df_raw.copy()
    df["district_original"] = df["district"]
    df["district"] = df["district"].str.strip().replace(SPELLING_FIX)
    df["outcome"] = df["dengue_result"].map(english).str.replace("Dengue ", "", regex=False)
    df["temp_f"] = pd.to_numeric(df["max_temperature_f"], errors="coerce")
    return df


# --------------------------------------------------------------------------
# Phase II: model-ready frames
# --------------------------------------------------------------------------
def _yes(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.startswith("Yes").astype(int)


def build_model_frame(df: pd.DataFrame, apply_temp_window: bool = True):
    """
    Return (X, y) in the *clean English schema* expected by every pipeline.

    X columns = FEATURES. Text categories are English labels ('Yes', 'No',
    'Not sure', 'Urban' ...). Temperatures outside 99-106 °F (the Phase I
    analysis window) become NaN; they are imputed INSIDE the model pipeline
    so the imputation value is learned from training folds only.
    """
    if "temp_f" not in df.columns:
        df = df.assign(temp_f=pd.to_numeric(df["max_temperature_f"], errors="coerce"))
    X = pd.DataFrame(index=df.index)
    for c in ["fever_days"] + PAIN_COLS + ["vomiting_per_day"]:
        X[c] = df[c].astype(float)
    temp = df["temp_f"].astype(float)
    X["temp_f"] = temp.where(temp.between(TEMP_LOW, TEMP_HIGH)) if apply_temp_window else temp
    for c in BINARY_FEATURES:
        X[c] = _yes(df[c])
    for c in ["household_dengue_exposure_14d", "stagnant_water", "ever_dengue"]:
        X[c] = df[c].map(english)
    X["area_type"] = df["area_type"].map(english).map(
        lambda s: next((v for k, v in AREA_LABELS.items() if s.startswith(k)), s))
    X = X[FEATURES]
    y = None
    if "outcome" in df.columns:
        y = (df["outcome"] == "Positive").astype(int)
    return X, y


def build_naive_frame(df: pd.DataFrame):
    """
    Step A input ("apply the models first"): the least possible preparation.
    Text columns are replaced by arbitrary integer codes, the temperature is
    only converted to a number (8 °F and 107 °F stay in), nothing is scaled.
    """
    X, y = build_model_frame(df, apply_temp_window=False)
    for c in NOMINAL_FEATURES:
        X[c] = X[c].astype("category").cat.codes.astype(float)
    return X, y


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def get_models(seed: int = SEED) -> dict:
    """Eight different classifiers (linear, distance, probabilistic, kernel,
    tree, bagging, boosting and neural families)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=seed),
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "SVM (RBF)": SVC(probability=True, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000,
                                              random_state=seed),
    }


PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "KNN": {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"]},
    "Naive Bayes": {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
    "SVM (RBF)": {"model__C": [0.5, 1, 5], "model__gamma": ["scale", 0.01, 0.05]},
    "Decision Tree": {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 10]},
    "Random Forest": {"model__n_estimators": [200, 400], "model__max_depth": [None, 8],
                      "model__min_samples_leaf": [1, 3]},
    "Gradient Boosting": {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1],
                          "model__max_depth": [2, 3]},
    "Neural Network (MLP)": {"model__hidden_layer_sizes": [(16,), (32, 16)],
                             "model__alpha": [1e-4, 1e-2]},
}


# --------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------
def naive_pipeline(model) -> Pipeline:
    """Step A: only a median fill for the missing temperature (sklearn cannot
    fit on NaN); no scaling, no one-hot encoding, no outlier handling."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", clone(model))])


def build_preprocessor(columns=None) -> ColumnTransformer:
    """Step B: numeric -> median impute + standardise; text categories ->
    one-hot ('Not sure' kept as its own category); yes/no symptoms pass through.
    `columns` optionally restricts the features (used for the RQ-group ablation)."""
    keep = lambda cols: [c for c in cols if columns is None or c in columns]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), keep(NUMERIC_FEATURES)),
        ("bin", "passthrough", keep(BINARY_FEATURES)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), keep(NOMINAL_FEATURES)),
    ], verbose_feature_names_out=False)


def preprocessed_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", clone(model))])


def pca_pipeline(model, n_components=0.90, seed: int = SEED) -> Pipeline:
    from sklearn.decomposition import PCA
    # every encoded column is standardised (also 0/1 and one-hot columns) so that
    # PCA is not driven by the scale of the features
    return Pipeline([("prep", build_preprocessor()),
                     ("scale_all", StandardScaler()),
                     ("pca", PCA(n_components=n_components, random_state=seed)),
                     ("model", clone(model))])


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
METRICS = ["Accuracy", "Precision", "Recall", "F1", "AUC", "MAE", "MSE", "RMSE"]


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """
    Classification metrics use the 0/1 prediction (threshold 0.5).
    MAE / MSE / RMSE compare the predicted PROBABILITY of 'Positive' with the
    true label (0/1). MSE is therefore the Brier score, and they are the
    regression-style error metrics requested for the comparison.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    mse = mean_squared_error(y_true, y_prob)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
        "MAE": mean_absolute_error(y_true, y_prob),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
    }


def cross_validate_models(pipeline_factory, models: dict, X, y, n_splits=5, n_repeats=2,
                          seed: int = SEED) -> pd.DataFrame:
    """Repeated stratified k-fold. Returns mean and std of every metric per model.
    `pipeline_factory(model)` must return an unfitted estimator."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for name, model in models.items():
        fold = []
        for tr, va in cv.split(X, y):
            est = pipeline_factory(model).fit(X.iloc[tr], y.iloc[tr])
            fold.append(compute_metrics(y.iloc[va], est.predict_proba(X.iloc[va])[:, 1]))
        f = pd.DataFrame(fold)
        rows.append({"Model": name, **{m: f[m].mean() for m in METRICS},
                     **{m + "_std": f[m].std() for m in METRICS}})
    return pd.DataFrame(rows).set_index("Model")


def rank_models(table: pd.DataFrame, columns=("Accuracy", "F1", "AUC", "RMSE")) -> pd.DataFrame:
    """Mean rank over Accuracy, F1, AUC (higher is better) and RMSE (lower is
    better). MAE and MSE are not ranked separately: they are computed from the
    same probabilities as RMSE and would count the same information three times."""
    ranks = pd.DataFrame({c: table[c].rank(ascending=(c == "RMSE"), method="min") for c in columns})
    out = table.copy()
    out["Mean rank"] = ranks.mean(axis=1)
    return out.sort_values(["Mean rank", "AUC"], ascending=[True, False])


# --------------------------------------------------------------------------
# Input helper used by the Streamlit app
# --------------------------------------------------------------------------
def prepare_single_input(values: dict) -> pd.DataFrame:
    """One user-entered record (dict keyed by FEATURES, English labels, symptoms
    as 0/1) -> one-row DataFrame in the model schema, temperature window applied."""
    row = pd.DataFrame([values])[FEATURES].copy()
    t = pd.to_numeric(row["temp_f"], errors="coerce")
    row["temp_f"] = t.where(t.between(TEMP_LOW, TEMP_HIGH))
    return row

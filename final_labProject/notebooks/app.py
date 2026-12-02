# %% [markdown]
# # Dengue Symptoms, Fever and Exposure Factors Among Survey Participants in Bangladesh
# ## End-to-End Project: Phase I (Mid-Term) + Phase II (Final-Term)
#
# **Course:** BDS3106 Programming for Data Science  |  **Dataset:** Mendeley Data survey, 1,018 participants
#
# This single notebook runs the whole project from the raw CSV to the saved model used by the Streamlit app.
# It follows the data-science phases required by the Phase II brief:
#
# | Part | Phase | What happens |
# |---|---|---|
# | **Phase I** | 1. Problem and research questions | RQ1-RQ4 (unchanged from the mid-term) |
# | | 2. Data understanding and EDA | structure, distributions, relationships |
# | | 3. Data cleaning | audit, justified fixes, verification, saved copy |
# | | 4. Descriptive RQ analysis | RQ1-RQ4 comparisons |
# | **Phase II** | 5. Modelling objective and data split | the RQ variables are used to separate Positive from Negative |
# | | 6. Step A: baseline models | 8 models on minimally prepared data |
# | | 7. Step B: preprocessing check | diagnose, fix, re-run the same 8 models |
# | | 8. Step C: dimensionality reduction | PCA, loadings, models on PCA components |
# | | 9. Step D: tuning, comparison, model selection | MAE, MSE, RMSE, Accuracy, F1, AUC |
# | | 10. Step E: interpretation against RQ1-RQ4 | which RQ block carries the signal |
# | | 11. Export for deployment | model + metadata for `app/streamlit_app.py` |
# | | 12. Discussion, limitations, conclusion | |
#
# **No new research question is added in Phase II.** The four mid-term questions stay the same; the models are an extra
# analytical tool to answer them with numbers that go beyond the descriptive tables.

# %% [markdown]
# ## 0. Setup

# %%
import json
import sys
import textwrap
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")
try:
    display
except NameError:            # running as a plain .py file
    display = print

# The notebook lives in notebooks/, so the project root is one folder up
PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

RAW_PATH = PROJECT_DIR / "data" / "raw" / "Dengue_Raw_Research_Data_v1.csv"
DATA_DIR = PROJECT_DIR / "data"
PROC_DIR = DATA_DIR / "processed"
FIG_DIR = PROJECT_DIR / "outputs" / "figures"
TAB_DIR = PROJECT_DIR / "outputs" / "tables"
MODEL_DIR = PROJECT_DIR / "models"
for d in (PROC_DIR, FIG_DIR, TAB_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.figsize"] = (9, 5)
plt.rcParams["figure.dpi"] = 100
COLORS = {"Positive": "#d9534f", "Negative": "#5bc0de"}     # same colours as the mid-term
ORDER = ["Positive", "Negative"]


def savefig(name):
    """Save the current figure to outputs/figures and show it."""
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def save_table(df, name, index=True):
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)


print("scikit-learn", sklearn.__version__, "| pandas", pd.__version__, "| project:", PROJECT_DIR.name)

# %% [markdown]
# ### Project helper code
# Cleaning, feature building, model zoo, pipelines and metric functions used below. This is the same code as `src/dengue_pipeline.py`
# (kept there for the Streamlit app); it is included here so that this notebook is fully self-contained.

# %%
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

np.random.seed(SEED)
RQ_COLORS = dict(zip(RQ_GROUPS, ["#f0ad4e", "#d9534f", "#5cb85c", "#337ab7"]))   # one colour per RQ block

# %% [markdown]
# # PHASE I: Problem, Data, Cleaning and Descriptive Analysis (Mid-Term)
#
# ## 1. Problem and Research Questions
#
# Dengue is a serious public-health problem in Bangladesh: the 2023 outbreak recorded 321,179 cases and 1,705 deaths [2].
# WHO lists high fever, headache, body aches, nausea and rash as common symptoms but notes that many infections are mild or
# silent [1]. Symptoms alone cannot diagnose dengue, so it is useful to see how symptoms and exposure factors differ between
# people who tested positive and people who tested negative.
#
# **Main question:** How do early symptoms, fever characteristics and reported exposure factors differ between
# dengue-positive and dengue-negative participants?
#
# 1. **RQ1:** How do fever duration and maximum temperature differ between the two groups?
# 2. **RQ2:** Which of the eight early symptoms show the largest difference in frequency between the groups?
# 3. **RQ3:** How do the four pain scores (0 to 10) and daily vomiting episodes differ between the groups?
# 4. **RQ4:** How does the dengue-positive proportion vary with household exposure, stagnant water, area type and previous dengue infection?
#
# **Dataset:** Naim & Hasan (2026), *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from
# Bangladesh*, Mendeley Data v1, doi:10.17632/t2h5528tc4.1, licence CC BY 4.0 [3]. The data are self-reported, contain no names
# or contact details, and the test results were not checked against laboratory records.

# %% [markdown]
# ## 2. Loading the Data

# %%
if not RAW_PATH.exists():
    raise FileNotFoundError(f"Raw data not found at {RAW_PATH}. Place the CSV in data/raw/ (see README.md).")

df_raw = load_raw(RAW_PATH)          # never modified below
print("Rows, columns:", df_raw.shape)
display(df_raw.head())

# %%
df_raw.info()

# %% [markdown]
# ## 3. Data Understanding and Exploratory Data Analysis
#
# | Group | Columns | Type |
# |---|---|---|
# | Demographics | `age`, `gender`, `district`, `area_type` | number / text |
# | Exposure | `ever_dengue`, `household_dengue_exposure_14d`, `stagnant_water` | text (Yes / No / Not sure) |
# | Fever | `fever_days`, `max_temperature_f` | number, temperature stored as text |
# | Pain scores (0 to 10) | `headache_severity`, `retro_orbital_pain`, `muscle_pain`, `joint_pain` | number |
# | Vomiting count | `vomiting_per_day` | number |
# | Early symptoms | 8 columns `early_*` | text (Yes / No) |
# | Outcome | `dengue_result` | text (Positive / Negative) |
#
# Text answers are bilingual (`Male (পুরুষ)`); the helper `english()` keeps the English part.

# %%
num_cols = ["age", "fever_days", "vomiting_per_day"] + PAIN_COLS

# Centre, spread, skewness and count of values outside the IQR fences
desc = df_raw[num_cols].describe().T
desc["median"] = df_raw[num_cols].median()
desc["IQR"] = desc["75%"] - desc["25%"]
desc["skewness"] = df_raw[num_cols].skew()
lo, hi = desc["25%"] - 1.5 * desc["IQR"], desc["75%"] + 1.5 * desc["IQR"]
desc["IQR outliers"] = [((df_raw[c] < lo[c]) | (df_raw[c] > hi[c])).sum() for c in num_cols]
display(desc[["count", "mean", "std", "min", "25%", "median", "75%", "max", "IQR", "skewness", "IQR outliers"]].round(2))

# %%
# Categorical variables: count and percentage of each category
cat_cols = ["dengue_result", "gender", "area_type", "ever_dengue", "household_dengue_exposure_14d", "stagnant_water"]
freq = pd.concat({c: df_raw[c].map(english).value_counts().to_frame("n") for c in cat_cols}, names=["variable", "category"])
freq["%"] = (freq["n"] / len(df_raw) * 100).round(2)
display(freq)

# Early symptoms: percentage answering "Yes"
symptom_pct = (df_raw[SYMPTOM_COLS].apply(lambda s: s.str.startswith("Yes")).mean() * 100).round(2)
symptom_pct.index = symptom_pct.index.str.replace("early_", "")
display(symptom_pct.sort_values(ascending=False).to_frame("% Yes"))

# %%
# Distributions of the numeric variables (mean dashed, median solid)
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), num_cols):
    sns.histplot(df_raw[col], bins=range(0, 12) if col in PAIN_COLS else 20, color="steelblue", ax=ax)
    ax.axvline(df_raw[col].median(), color="darkgreen", label="median")
    ax.axvline(df_raw[col].mean(), color="crimson", linestyle="--", label="mean")
    ax.set(title=col, xlabel="", ylabel="Participants")
    ax.legend(fontsize=8)
axes.ravel()[-1].axis("off")
plt.suptitle("Distribution of numeric variables", fontweight="bold")
plt.tight_layout()
savefig("01_numeric_distributions")

# %%
# Data irregularities found during exploration: temperature values and district spelling
temp_num = pd.to_numeric(df_raw["max_temperature_f"], errors="coerce")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
temp_counts = temp_num.value_counts().sort_index()
cols = ["#d9534f" if (v < TEMP_LOW or v > TEMP_HIGH) else "steelblue" for v in temp_counts.index]
axes[0].bar(range(len(temp_counts)), temp_counts.values, color=cols, edgecolor="black")
axes[0].set_xticks(range(len(temp_counts)))
axes[0].set_xticklabels([f"{v:g}" for v in temp_counts.index])
axes[0].set(title=f"Maximum temperature values (red = outside {TEMP_LOW}-{TEMP_HIGH} °F)", xlabel="Temperature (°F)", ylabel="Participants")
raw_top = df_raw["district"].value_counts().head(8)
axes[1].barh([repr(d) for d in raw_top.index], raw_top.values, color="steelblue", edgecolor="black")
axes[1].invert_yaxis()
axes[1].set(title="Top district values as stored ('Dhaka ' and 'Dhaka' are separate)", xlabel="Participants")
plt.tight_layout()
savefig("02_data_irregularities")

# %%
# Relationships between numeric variables (Spearman, suits skewed and whole-number scores)
corr_df = df_raw[["age", "fever_days", "vomiting_per_day"] + PAIN_COLS].assign(temp_f=temp_num.where(temp_num.between(TEMP_LOW, TEMP_HIGH)))
corr = corr_df.corr(method="spearman")
plt.figure(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Spearman correlation of numeric variables")
savefig("03_spearman_correlation")
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().abs().sort_values(ascending=False)
print("Strongest pairs:\n", pairs.head(3).round(2).to_string())

# %% [markdown]
# **EDA findings (Phase I):** 630 participants are positive and 388 negative (61.9% positive); 75% are male, 82% urban and 71% from Dhaka.
# Headache, muscle and joint pain are skewed towards high scores (about 40% rate headache 10), so medians describe them better than means.
# Nausea, fatigue and appetite loss are the most common symptoms. No pair of numeric variables reaches |rho| = 0.70, so all variables are kept.
# The temperature column contains one text entry, one implausible value (8 °F) and two values of 107 °F, and the district column has trailing spaces and spelling variants.

# %% [markdown]
# ## 4. Data Cleaning
#
# Every issue is counted first, then only fixes that can be justified are applied to a **copy**, then the counts are repeated.
#
# ### 4.1 Inspecting the raw data

# %%
print("Columns with missing values:\n", df_raw.isna().sum()[lambda s: s > 0].to_string())
print("\nDuplicate rows:", df_raw.duplicated().sum())

text_cols = [c for c in df_raw.columns if not pd.api.types.is_numeric_dtype(df_raw[c])]
audit = []
for col in text_cols:
    s = df_raw[col].dropna().astype(str)
    audit.append({"column": col, "distinct values": s.nunique(),
                  "values with extra spaces": (s != s.str.strip()).sum(),
                  "case-only variants": s.str.strip().nunique() - s.str.strip().str.lower().nunique(),
                  "bilingual labels": s.str.contains("(", regex=False).sum()})
display(pd.DataFrame(audit))

# %%
temp_text = df_raw["max_temperature_f"]
print("Missing temperature entries:", temp_text.isna().sum())
print("Non-numeric entries:", temp_text[temp_num.isna() & temp_text.notna()].tolist())
print("Values <= 90 °F:", temp_num[temp_num <= 90].tolist(), "| Values >= 107 °F:", temp_num[temp_num >= 107].tolist())
print("Distinct district values (raw / trimmed):", df_raw["district"].nunique(), "/", df_raw["district"].str.strip().nunique())
print("fever_days = 0:", (df_raw["fever_days"] == 0).sum(), "| pain scores outside 0-10:", ((df_raw[PAIN_COLS] < 0) | (df_raw[PAIN_COLS] > 10)).sum().sum())
for col in ["stagnant_water", "household_dengue_exposure_14d"]:
    print(f"'Not sure' in {col}:", df_raw[col].str.startswith("Not sure").sum())

# %% [markdown]
# **Issues found and decisions**
#
# | Issue | Column | Records | Decision |
# |---|---|---|---|
# | Missing temperature | `max_temperature_f` | 12 | Keep missing; imputed later **inside** the model pipeline (training folds only) |
# | Text in a numeric column (`Munshiganj`) | `max_temperature_f` | 1 | Becomes missing |
# | Implausible value (8 °F) | `max_temperature_f` | 1 | Outside 99-106 °F window, treated as missing for temperature |
# | Very high value (107 °F) | `max_temperature_f` | 2 | Outside window (Phase I sensitivity run showed no change) |
# | Trailing spaces in district | `district` | 296 | Trim |
# | District spelling variants | `district` | 4 | Map to standard spelling |
# | `fever_days = 0` | `fever_days` | 2 | Keep |
# | "Not sure" answers | `stagnant_water`, `household_dengue_exposure_14d` | 98, 7 | Keep as its own category |
# | Duplicate rows | all | 0 | Nothing to remove |
#
# No rows are deleted (there is no participant ID, so identical rows could be different people).
#
# ### 4.2 Applying the cleaning steps and verifying

# %%
df = clean_data(df_raw)              # copy with district_original, outcome, temp_f

assert len(df) == len(df_raw) == 1018
assert set(df["outcome"]) == {"Positive", "Negative"}
assert df["district"].nunique() == 18
assert df["max_temperature_f"].equals(df_raw["max_temperature_f"])

original_cols = list(df_raw.columns)
def issue_counts(data):
    return {"rows": len(data), "missing cells": data[original_cols].isna().sum().sum(),
            "duplicate rows": data[original_cols].duplicated().sum(),
            "district values with extra spaces": (data["district"] != data["district"].str.strip()).sum(),
            "distinct district names": data["district"].nunique()}
display(pd.DataFrame({"raw data": issue_counts(df_raw), "cleaned copy": issue_counts(df)}))
print("District values corrected:", (df["district"] != df["district_original"]).sum())

df.to_csv(DATA_DIR / "Dengue_working_copy.csv", index=False)
print("Saved cleaned dataset ->", DATA_DIR / "Dengue_working_copy.csv")

# %% [markdown]
# ## 5. Descriptive Analysis of the Research Questions (Phase I)
#
# ### 5.1 Sample overview

# %%
n_pos, n_neg = (df["outcome"] == "Positive").sum(), (df["outcome"] == "Negative").sum()
print(f"Positive: {n_pos} ({n_pos/len(df):.2%})   Negative: {n_neg} ({n_neg/len(df):.2%})")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
counts = df["outcome"].value_counts()[ORDER]
sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=COLORS, legend=False, ax=axes[0])
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 10, f"{v} ({v/len(df):.1%})", ha="center")
axes[0].set(title="Recorded dengue test result", xlabel="", ylabel="Participants", ylim=(0, 720))
sns.histplot(df["age"], bins=20, color="steelblue", ax=axes[1])
axes[1].set(title="Age of participants", xlabel="Age (years)", ylabel="Participants")
plt.tight_layout()
savefig("04_sample_overview")

# %% [markdown]
# About 62% of participants tested positive. This describes the dataset, **not** dengue prevalence in Bangladesh.
#
# ### 5.2 RQ1: Fever duration and maximum temperature
# Temperature uses entries from 99 to 106 °F (a data-quality window, not a clinical fever definition).

# %%
def summarize(data, col):
    g = data.groupby("outcome")[col]
    out = pd.DataFrame({"n": g.count(), "median": g.median(), "IQR": g.quantile(.75) - g.quantile(.25),
                        "mean": g.mean(), "min": g.min(), "max": g.max()})
    return out.loc[ORDER].round(2)

df_temp = df[df["temp_f"].between(TEMP_LOW, TEMP_HIGH)]
print("Fever duration (days)"); display(summarize(df, "fever_days"))
print("Maximum temperature (°F), 99-106 window"); display(summarize(df_temp, "temp_f"))
print("Median temperature with the two 107 °F values included:")
print(df[df["temp_f"].between(TEMP_LOW, 107)].groupby("outcome")["temp_f"].median().loc[ORDER].to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.boxplot(data=df, x="outcome", y="fever_days", order=ORDER, hue="outcome", palette=COLORS, legend=False, ax=axes[0])
axes[0].set(title="Fever duration", xlabel="", ylabel="Days")
sns.boxplot(data=df_temp, x="outcome", y="temp_f", order=ORDER, hue="outcome", palette=COLORS, legend=False, ax=axes[1])
axes[1].set(title="Maximum temperature (99-106 °F)", xlabel="", ylabel="°F")
plt.tight_layout()
savefig("05_rq1_fever")

# %% [markdown]
# **RQ1 finding:** fever duration is similar in both groups (median 7 vs 6 days); temperature shows a clearer gap (median 104 vs 102 °F).
#
# ### 5.3 RQ2: Early symptoms

# %%
symptom_names = {"early_appetite_loss": "Appetite loss", "early_fatigue": "Fatigue / weakness", "early_nausea": "Nausea",
                 "early_bleeding": "Bleeding", "early_rash": "Rash", "early_diarrhea": "Diarrhea",
                 "early_chills": "Chills / shivering", "early_abdominal_pain": "Abdominal pain"}
yes = df[list(symptom_names)].apply(lambda s: s.str.startswith("Yes"))
rq2 = (yes.groupby(df["outcome"]).mean().T * 100)[ORDER]
rq2["Difference (pp)"] = rq2["Positive"] - rq2["Negative"]
rq2.index = rq2.index.map(symptom_names)
rq2 = rq2.sort_values("Difference (pp)", ascending=False).round(2)
rq2.columns = ["Positive (%)", "Negative (%)", "Difference (pp)"]
display(rq2)

colors = ["#d9534f" if d > 0 else "#5bc0de" for d in rq2["Difference (pp)"]]
ax = rq2["Difference (pp)"].plot.barh(color=colors, edgecolor="black", figsize=(9, 4.5))
ax.invert_yaxis(); ax.axvline(0, color="black", linewidth=1)
for i, d in enumerate(rq2["Difference (pp)"]):
    ax.text(d + (1.5 if d >= 0 else -1.5), i, f"{d:+.1f}", va="center", ha="left" if d >= 0 else "right")
ax.set(title="Early symptoms: positive % minus negative %", xlabel="Difference (percentage points)", ylabel="", xlim=(-50, 85))
plt.tight_layout()
savefig("06_rq2_symptoms")

# %% [markdown]
# **RQ2 finding:** appetite loss (+69 pp), fatigue (+59 pp) and nausea (+33 pp) are far more common in the positive group; abdominal pain (-33 pp), diarrhea (-22 pp) and chills (-12 pp) are more common in the negative group; rash is similar and bleeding is rare.
#
# ### 5.4 RQ3: Pain scores and vomiting

# %%
def iqr(s):
    return s.quantile(.75) - s.quantile(.25)

score_cols = PAIN_COLS + ["vomiting_per_day"]
medians = df.groupby("outcome")[score_cols].median().loc[ORDER]
spreads = df.groupby("outcome")[score_cols].agg(iqr).loc[ORDER]
names3 = {"headache_severity": "Headache", "retro_orbital_pain": "Retro-orbital pain", "muscle_pain": "Muscle pain",
          "joint_pain": "Joint pain", "vomiting_per_day": "Vomiting per day"}
display(pd.DataFrame({f"{g} median (IQR)": [f"{medians.loc[g, c]:g} ({spreads.loc[g, c]:g})" for c in score_cols] for g in ORDER},
                     index=[names3[c] for c in score_cols]))

pain_long = df.melt(id_vars="outcome", value_vars=PAIN_COLS, var_name="symptom", value_name="score")
pain_long["symptom"] = pain_long["symptom"].map({"headache_severity": "Headache", "retro_orbital_pain": "Behind the eyes",
                                                 "muscle_pain": "Muscle pain", "joint_pain": "Joint pain"})
fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.3, 1]})
sns.boxplot(data=pain_long, x="symptom", y="score", hue="outcome", hue_order=ORDER, palette=COLORS, ax=axes[0])
axes[0].set(title="Pain scores (0 = none, 10 = severe)", xlabel="", ylabel="Score")
sns.boxplot(data=df, x="outcome", y="vomiting_per_day", order=ORDER, hue="outcome", palette=COLORS, legend=False, ax=axes[1])
axes[1].set(title="Vomiting episodes per day", xlabel="", ylabel="Episodes")
plt.tight_layout()
savefig("07_rq3_pain_vomiting")

# %% [markdown]
# **RQ3 finding:** all four pain scores are higher in the positive group (headache 10 vs 7, muscle pain 9 vs 6, joint pain 8 vs 6, behind the eyes 6 vs 3) and so is vomiting (median 3 vs 0), but the groups overlap.
#
# ### 5.5 RQ4: Exposure factors

# %%
exposures = {"household_dengue_exposure_14d": "Dengue case in household (14 days)", "stagnant_water": "Stagnant water nearby",
             "area_type": "Area type", "ever_dengue": "Previous dengue infection"}
tables = []
for col, title in exposures.items():
    g = df.groupby(df[col].map(english))["outcome"].agg(n="size", positive=lambda s: (s == "Positive").sum())
    g["positive_%"] = (g["positive"] / g["n"] * 100).round(2)
    g = g.reset_index().rename(columns={col: "category"})
    g.insert(0, "factor", title)
    tables.append(g)
rq4 = pd.concat(tables, ignore_index=True)
display(rq4)

overall = (df["outcome"] == "Positive").mean() * 100
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, (factor, g) in zip(axes.ravel(), rq4.groupby("factor", sort=False)):
    g = g.sort_values("positive_%", ascending=False)
    cols = ["grey" if c.lower().startswith("not sure") else "#d9534f" for c in g["category"]]
    bars = ax.bar([textwrap.fill(c, 14) for c in g["category"]], g["positive_%"], color=cols, edgecolor="black")
    ax.axhline(overall, color="navy", linestyle="--", label=f"Overall ({overall:.1f}%)")
    for bar, pos, n in zip(bars, g["positive"], g["n"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%\n({pos}/{n})", ha="center", fontsize=9)
    ax.set(title=factor, ylabel="Dengue-positive (%)", ylim=(0, 95))
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="upper right", fontsize=8)
plt.suptitle("Dengue-positive proportion by exposure factor (labels: positive/total)", fontweight="bold")
plt.tight_layout()
savefig("08_rq4_exposure")

# %% [markdown]
# **RQ4 finding:** a household case (70.5% vs 59.0%), stagnant water (63.1% vs 51.5%, with "Not sure" highest at 71.4%) and a previous infection (70.3% vs 61.3%) go with a higher positive share; area type differs little. Some groups are small, so differences of about 10 points or less should be read with care.
#
# Phase I stayed descriptive. Its own "next steps" list ended with *"consider a predictive model only after proper validation"*. Phase II does exactly that, using the same variables and the same four questions.

# %% [markdown]
# ---
# # PHASE II: Analytical and Machine-Learning Modelling (Final-Term)
#
# ## 6. Modelling Objective, Features and Data Split
#
# **Objective.** Phase I compared the two groups one variable at a time. Phase II asks the same four questions with a model:
# *how well do the RQ1-RQ4 variables, taken together, separate Positive from Negative participants, and which RQ block carries
# that signal?* The task is therefore **binary classification** (Positive = 1). The model is used to **quantify the RQs**,
# not to diagnose dengue.
#
# **Features (19, all belong to an RQ):**
#
# | RQ | Features |
# |---|---|
# | RQ1 | `fever_days`, `temp_f` |
# | RQ2 | 8 early symptoms (nausea, rash, bleeding, abdominal pain, fatigue, appetite loss, chills, diarrhea) |
# | RQ3 | 4 pain scores, `vomiting_per_day` |
# | RQ4 | household exposure, stagnant water, previous dengue, area type |
#
# Age, gender and district are **not** used because no research question concerns them (and 71% of rows share one district).
#
# **Evaluation design (to avoid leakage):**
# 1. 80/20 stratified split; the 20% **test set is not touched** until the final comparison.
# 2. All comparisons and model selection use **repeated stratified 5-fold cross-validation (2 repeats) on the training set**.
# 3. Every preprocessing step (imputation, scaling, one-hot, PCA) lives **inside the pipeline**, so it is learned from training folds only.
#
# **Metrics.** Accuracy, Precision, Recall, **F1**, **AUC** (class-label quality and ranking quality) and **MAE, MSE, RMSE**.
# MAE/MSE/RMSE compare the predicted probability of "Positive" with the true 0/1 label, so MSE equals the Brier score; lower is better.

# %%
X, y = build_model_frame(df)                 # clean English schema, temp outside 99-106 -> NaN
Xn, _ = build_naive_frame(df)                # Step A input: integer codes, raw temperature

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
Xn_train, Xn_test = Xn.loc[X_train.index], Xn.loc[X_test.index]

print("Features:", X.shape[1], "| train:", X_train.shape, "| test:", X_test.shape)
print("Positive share  train: %.3f   test: %.3f" % (y_train.mean(), y_test.mean()))
display(X_train.head())

models = get_models()
print("\nModels:", list(models))

# Reference point: a model that always predicts the majority class
dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
dummy_test = compute_metrics(y_test, dummy.predict_proba(X_test)[:, 1])
print("\nMajority-class reference on the test set: accuracy %.3f, AUC %.3f" % (dummy_test["Accuracy"], dummy_test["AUC"]))

# %% [markdown]
# ## 7. Step A: Apply the Models First (Baseline, Minimal Preparation)
#
# Following the instructor's order, eight different classifiers are applied **before** any preprocessing is designed.
# Step A uses the least possible preparation: text categories become arbitrary integer codes, the temperature is only converted
# to a number (8 °F and 107 °F stay in), a median fill handles the missing temperatures (scikit-learn cannot fit on NaN) and nothing is scaled.

# %%
cv_A = cross_validate_models(naive_pipeline, models, Xn_train, y_train)
tableA = rank_models(cv_A)
show_cols = ["Accuracy", "Precision", "Recall", "F1", "AUC", "MAE", "MSE", "RMSE", "Mean rank"]
print("STEP A: cross-validated metrics (mean of 10 folds), training set")
display(tableA[show_cols].round(4))
save_table(tableA, "stepA_baseline_cv")

# %%
def plot_metric_bars(table, title, name, metrics=("Accuracy", "F1", "AUC", "RMSE")):
    """Grouped bar chart of selected metrics with fold standard deviation as error bars."""
    t = table.loc[table.index]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.6), sharey=True)
    for ax, m in zip(axes, metrics):
        ax.barh(t.index, t[m], xerr=t[m + "_std"], color="steelblue", edgecolor="black", capsize=3)
        ax.invert_yaxis()
        for i, v in enumerate(t[m]):
            ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
        lo_, hi_ = (0, t[m].max() * 1.25) if m == "RMSE" else (max(0, t[m].min() - 0.08), 1.04)
        ax.set(title=m + (" (lower is better)" if m in ("MAE", "MSE", "RMSE") else ""), xlim=(lo_, hi_))
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    savefig(name)

plot_metric_bars(tableA, "Step A: baseline models (minimal preparation)", "09_stepA_baseline")

# %% [markdown]
# ## 8. Step B: Check Whether Preprocessing Is Needed
#
# The baseline results are inspected first. The diagnostics below look for the problems that would hurt each model family.

# %%
print("1) Feature scales (models based on distances or gradients are scale-sensitive)")
display(X_train[NUMERIC_FEATURES].describe().T[["min", "mean", "std", "max"]].round(2))

print("\n2) Temperature problems still present in the Step A frame")
print("   missing in Step A frame:", Xn_train["temp_f"].isna().sum(), "| values < 99 or > 106:",
      (~Xn_train["temp_f"].dropna().between(TEMP_LOW, TEMP_HIGH)).sum(),
      "| smallest value:", Xn_train["temp_f"].min())

print("\n3) Text categories turned into arbitrary integer codes in Step A (implies a false order)")
for c in NOMINAL_FEATURES:
    print(f"   {c}: {X_train[c].value_counts().to_dict()}")

print("\n4) Class balance (train):", y_train.value_counts(normalize=True).round(3).to_dict())
print("5) Skewness of numeric features:", X_train[NUMERIC_FEATURES].skew().round(2).to_dict())

# %% [markdown]
# **Preprocessing decisions**
#
# | Diagnostic | Problem | Fix (inside the pipeline) | Helps |
# |---|---|---|---|
# | Scales differ (temperature about 100, scores 0-10, vomiting 0-6) | Distance/gradient models are dominated by large-scale features | `StandardScaler` on numeric features | KNN, SVM, MLP, Logistic Regression |
# | Missing temperature and 8 / 107 °F values | One impossible value and missing data | Out-of-window values set to NaN, then **median imputation fitted on training folds only** | all |
# | Integer codes for text categories | "Yes / No / Not sure" and three area types get a false numeric order | `OneHotEncoder`, "Not sure" kept as its own category (Phase I decision) | LR, KNN, SVM, MLP |
# | Class balance 62 / 38 | Moderate, not severe | Stratified splits and F1 + AUC reporting; no resampling | evaluation |
# | Skew of the pain scores | Ceiling effect at 10 | Not transformed; trees ignore skew and scores stay interpretable | none needed |
#
# The 8 yes/no symptoms are already 0/1 and are passed through unchanged. The same eight models are now re-run on the preprocessed pipeline.

# %%
cv_B = cross_validate_models(preprocessed_pipeline, models, X_train, y_train)
tableB = rank_models(cv_B)
print("STEP B: cross-validated metrics after preprocessing, training set")
display(tableB[show_cols].round(4))
save_table(tableB, "stepB_preprocessed_cv")
plot_metric_bars(tableB, "Step B: models after preprocessing", "10_stepB_preprocessed")

# %%
# Did preprocessing help? Difference B - A for each model
delta = pd.DataFrame({"AUC (A)": cv_A["AUC"], "AUC (B)": cv_B["AUC"], "AUC change": cv_B["AUC"] - cv_A["AUC"],
                      "F1 (A)": cv_A["F1"], "F1 (B)": cv_B["F1"], "F1 change": cv_B["F1"] - cv_A["F1"],
                      "RMSE (A)": cv_A["RMSE"], "RMSE (B)": cv_B["RMSE"], "RMSE change": cv_B["RMSE"] - cv_A["RMSE"]})
display(delta.round(4))
save_table(delta, "stepA_vs_stepB")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, m in zip(axes, ["AUC", "F1", "RMSE"]):
    idx = np.arange(len(cv_A))
    ax.barh(idx - 0.2, cv_A[m], 0.4, label="A: minimal prep", color="#bbbbbb", edgecolor="black")
    ax.barh(idx + 0.2, cv_B[m], 0.4, label="B: preprocessed", color="steelblue", edgecolor="black")
    ax.set_yticks(idx); ax.set_yticklabels(cv_A.index if m == "AUC" else [])
    ax.invert_yaxis()
    ax.set(title=m + (" (lower is better)" if m == "RMSE" else ""),
           xlim=(0, cv_A[m].max() * 1.25) if m == "RMSE" else (max(0, min(cv_A[m].min(), cv_B[m].min()) - 0.05), 1.01))
    ax.legend(fontsize=8)
plt.suptitle("Effect of preprocessing (cross-validated, training set)", fontweight="bold")
plt.tight_layout()
savefig("11_preprocessing_effect")

# %% [markdown]
# ## 9. Step C: Dimensionality Reduction (PCA) to See What Drives the Data
#
# PCA is fitted on the **training set only**, after the Step B preprocessing, and **every encoded column is standardised** (including the 0/1
# symptoms and the one-hot columns) so that no feature dominates just because of its scale.
# PCA is *unsupervised*: it shows which features dominate the **variance** of the data, not which ones predict the result. Therefore the
# supervised importance in Step E is used alongside it.

# %%
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
prep = Pipeline([("prep", build_preprocessor()), ("scale_all", StandardScaler())]).fit(X_train)
Z_train = prep.transform(X_train)
feat_names = prep.get_feature_names_out()
print("Encoded features after preprocessing:", Z_train.shape[1])

pca_full = PCA(random_state=SEED).fit(Z_train)
evr, cum = pca_full.explained_variance_ratio_, np.cumsum(pca_full.explained_variance_ratio_)
n80, n90, n95 = [int(np.searchsorted(cum, t) + 1) for t in (0.80, 0.90, 0.95)]
print(f"Components for 80% / 90% / 95% of the variance: {n80} / {n90} / {n95}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
k = np.arange(1, len(evr) + 1)
axes[0].bar(k, evr * 100, color="steelblue", edgecolor="black")
axes[0].plot(k, cum * 100, "o-", color="crimson", label="cumulative")
axes[0].axhline(90, color="grey", linestyle="--", label="90%")
axes[0].set(title="Scree plot", xlabel="Principal component", ylabel="Explained variance (%)")
axes[0].legend()
pcs = pca_full.transform(Z_train)
for lab, col in zip(["Positive", "Negative"], [COLORS["Positive"], COLORS["Negative"]]):
    m = (y_train.values == (1 if lab == "Positive" else 0))
    axes[1].scatter(pcs[m, 0], pcs[m, 1], s=14, alpha=0.5, color=col, label=lab)
axes[1].set(title="Training participants in the first two components", xlabel=f"PC1 ({evr[0]:.1%})", ylabel=f"PC2 ({evr[1]:.1%})")
axes[1].legend()
plt.tight_layout()
savefig("12_pca_scree_scatter")

# %%
# Loadings: weight of each encoded feature in each component
loadings = pd.DataFrame(pca_full.components_.T, index=feat_names, columns=[f"PC{i}" for i in k])
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, pc in zip(axes, ["PC1", "PC2", "PC3"]):
    s = loadings[pc].reindex(loadings[pc].abs().sort_values(ascending=False).index)[:10][::-1]
    ax.barh(s.index, s.values, color=["#d9534f" if v > 0 else "#5bc0de" for v in s.values], edgecolor="black")
    ax.axvline(0, color="black", linewidth=1)
    ax.set(title=f"{pc} ({evr[int(pc[2:]) - 1]:.1%}): top 10 loadings")
plt.tight_layout()
savefig("13_pca_loadings")

# %%
# PCA-based feature influence: squared loadings on the three leading components (PC1-PC3), weighted by the variance each explains.
# A large value means the feature takes a large part in the main directions along which the participants differ.
N_INFL = 3
w = (loadings.iloc[:, :N_INFL] ** 2).mul(evr[:N_INFL], axis=1).sum(axis=1)
w = w / w.sum()

def to_original(enc_name):
    for c in FEATURES:
        if enc_name == c or enc_name.startswith(c + "_"):
            return c
pca_importance = w.groupby([to_original(n) for n in w.index]).sum().sort_values(ascending=False)
pca_rq = pd.Series({g: pca_importance[cols].sum() for g, cols in RQ_GROUPS.items()}).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [2, 1]})
rq_of = {c: g for g, cols in RQ_GROUPS.items() for c in cols}
s = pca_importance.sort_values()
axes[0].barh([FEATURE_LABELS[c] for c in s.index], s.values * 100, color=[RQ_COLORS[rq_of[c]] for c in s.index], edgecolor="black")
axes[0].set(title=f"PCA influence per original feature (PC1-PC{N_INFL})", xlabel="Share of weighted squared loadings (%)")
axes[1].barh(pca_rq.index[::-1], pca_rq.values[::-1] * 100, color=[RQ_COLORS[g] for g in pca_rq.index[::-1]], edgecolor="black")
axes[1].set(title="PCA influence per RQ block", xlabel="%")
plt.tight_layout()
savefig("14_pca_feature_influence")
display(pd.DataFrame({"PCA influence (%)": (pca_importance * 100).round(2)}).assign(RQ=lambda d: d.index.map(rq_of)).head(10))

# %%
# Models on PCA components (standardise all encoded columns, keep components for 90% of the variance; learned inside each fold)
cv_C = cross_validate_models(lambda m: pca_pipeline(m, 0.90), models, X_train, y_train)
tableC = rank_models(cv_C)
print("STEP C: cross-validated metrics with PCA (90% variance) after preprocessing")
display(tableC[show_cols].round(4))
save_table(tableC, "stepC_pca_cv")

# How many components does a simple model need? Cross-validated AUC against the number of components
lr = models["Logistic Regression"]
sweep = []
for kc in range(1, Z_train.shape[1] + 1):
    r = cross_validate_models(lambda m, kc=kc: pca_pipeline(m, kc), {"LR": lr}, X_train, y_train, n_repeats=1)
    sweep.append({"components": kc, "AUC": r.loc["LR", "AUC"], "F1": r.loc["LR", "F1"]})
sweep = pd.DataFrame(sweep)
plt.figure(figsize=(8, 4.2))
plt.plot(sweep["components"], sweep["AUC"], "o-", label="AUC")
plt.plot(sweep["components"], sweep["F1"], "s-", label="F1")
plt.axvline(n90, color="grey", linestyle="--", label=f"90% variance ({n90})")
plt.xlabel("Number of principal components"); plt.ylabel("Cross-validated score"); plt.legend(); plt.grid(alpha=.3)
plt.title("Logistic Regression: score against number of PCA components")
savefig("15_pca_component_sweep")

# %%
# Compare the three representations model by model
comp = pd.DataFrame({"AUC A": cv_A["AUC"], "AUC B": cv_B["AUC"], "AUC C (PCA)": cv_C["AUC"],
                     "F1 A": cv_A["F1"], "F1 B": cv_B["F1"], "F1 C (PCA)": cv_C["F1"],
                     "RMSE A": cv_A["RMSE"], "RMSE B": cv_B["RMSE"], "RMSE C (PCA)": cv_C["RMSE"]})
display(comp.round(4))
save_table(comp, "stepA_B_C_comparison")
mean_auc = {"B (preprocessed)": cv_B["AUC"].mean(), "C (PCA)": cv_C["AUC"].mean()}
print("Average AUC over the 8 models:", {k: round(v, 4) for k, v in mean_auc.items()})
USE_PCA = mean_auc["C (PCA)"] > mean_auc["B (preprocessed)"] + 0.002      # PCA must clearly help to be kept
print("Representation used for tuning ->", "PCA components" if USE_PCA else "full preprocessed features (PCA does not improve the models)")

# %% [markdown]
# ## 10. Step D: Hyper-parameter Tuning, Model Comparison and Selection
#
# Each of the eight models is tuned with `GridSearchCV` (5-fold, scoring = AUC) on the **training set** using the representation chosen in Step C.
# The tuned models are then re-scored with a *different* repeated cross-validation seed so that every metric (not only AUC) is
# available for the comparison. The model with the best **mean rank over Accuracy, F1, AUC and RMSE** is selected; AUC breaks ties.
# Only then are the tuned models evaluated once on the untouched **test set**.

# %%
factory = (lambda m: pca_pipeline(m, 0.90)) if USE_PCA else preprocessed_pipeline
inner_cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

tuned, best_params, grid_auc = {}, {}, {}
for name, model in models.items():
    gs = GridSearchCV(factory(model), PARAM_GRIDS[name], scoring="roc_auc", cv=inner_cv, n_jobs=-1)
    gs.fit(X_train, y_train)
    tuned[name] = gs.best_estimator_
    best_params[name] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    grid_auc[name] = gs.best_score_
    print(f"{name:22s} best AUC {gs.best_score_:.4f}  {best_params[name]}")

# %%
cv_D = cross_validate_models(lambda est: clone(est), tuned, X_train, y_train, seed=7)
tableD = rank_models(cv_D)
tableD.insert(0, "Best parameters", pd.Series({k: str(v) for k, v in best_params.items()}))
print("STEP D: tuned models, cross-validated metrics (seed 7) with mean rank")
display(tableD[["Best parameters"] + show_cols].round(4))
save_table(tableD, "stepD_tuned_cv")
plot_metric_bars(tableD, "Step D: tuned models (cross-validated)", "16_stepD_tuned")

best_name = tableD.index[0]
print("\nSelected model (best mean rank on cross-validation):", best_name)

# %%
# One final look at the test set: fit every tuned model on the full training set and score the held-out 20%
test_rows, test_prob = [], {}
for name, est in tuned.items():
    est = clone(est).fit(X_train, y_train)
    p = est.predict_proba(X_test)[:, 1]
    test_prob[name] = p
    test_rows.append({"Model": name, **compute_metrics(y_test, p)})
test_rows.append({"Model": "Majority-class reference", **dummy_test})
tableTest = pd.DataFrame(test_rows).set_index("Model")
print("TEST SET (204 participants never used for fitting or selection)")
display(tableTest.round(4).sort_values("AUC", ascending=False))
save_table(tableTest, "final_test_metrics")

# %%
# ROC curves of all tuned models and the confusion matrix of the selected model
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
for name, p in test_prob.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[0].plot(fpr, tpr, lw=2.5 if name == best_name else 1.2, label=f"{name} (AUC {tableTest.loc[name, 'AUC']:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", label="chance")
axes[0].set(title="ROC curves on the test set", xlabel="False positive rate", ylabel="True positive rate")
axes[0].legend(fontsize=8, loc="lower right")

pred_best = (test_prob[best_name] >= 0.5).astype(int)
ConfusionMatrixDisplay(confusion_matrix(y_test, pred_best), display_labels=["Negative", "Positive"]).plot(ax=axes[1], cmap="Blues", colorbar=False)
axes[1].set_title(f"Confusion matrix: {best_name}")
plt.tight_layout()
savefig("17_roc_confusion")
print(classification_report(y_test, pred_best, target_names=["Negative", "Positive"], digits=3))

# %%
# Uncertainty of the selected model on the test set: bootstrap 95% intervals (1,000 resamples)
rng = np.random.default_rng(SEED)
yt, pb = y_test.values, test_prob[best_name]
boot = []
for _ in range(1000):
    i = rng.integers(0, len(yt), len(yt))
    if len(np.unique(yt[i])) == 2:
        boot.append(compute_metrics(yt[i], pb[i]))
boot = pd.DataFrame(boot)
ci = boot.quantile([0.025, 0.975]).T.rename(columns={0.025: "2.5%", 0.975: "97.5%"})
ci.insert(0, "Test value", pd.Series(compute_metrics(yt, pb)))
display(ci.loc[METRICS].round(4))
save_table(ci.loc[METRICS], "final_test_bootstrap_ci")

# %% [markdown]
# ## 11. Step E: Interpretation against RQ1-RQ4
#
# The selected model is explained with three complementary views: (1) permutation importance of every feature on the test set
# (drop in AUC when one column is shuffled), (2) the same for each **RQ block** shuffled jointly, and (3) an ablation that
# retrains the model without one RQ block. The PCA influence from Step C is compared with the supervised result.

# %%
best_est = clone(tuned[best_name]).fit(X_train, y_train)
base_auc = compute_metrics(y_test, best_est.predict_proba(X_test)[:, 1])["AUC"]
from sklearn.metrics import roc_auc_score

def perm_drop(cols, repeats=30, seed=SEED):
    """Mean and std of the AUC drop on the test set when `cols` are shuffled together."""
    r = np.random.default_rng(seed)
    drops = []
    for _ in range(repeats):
        Xp = X_test.copy()
        idx = r.permutation(len(Xp))
        Xp[cols] = X_test[cols].iloc[idx].values
        drops.append(base_auc - roc_auc_score(y_test, best_est.predict_proba(Xp)[:, 1]))
    return np.mean(drops), np.std(drops)

feat_imp = pd.DataFrame([perm_drop([c]) for c in FEATURES], index=FEATURES, columns=["AUC drop", "std"])
feat_imp["RQ"] = feat_imp.index.map(rq_of)
feat_imp = feat_imp.sort_values("AUC drop", ascending=False)
feat_imp.index = feat_imp.index.map(lambda c: c)
display(feat_imp.assign(feature=[FEATURE_LABELS[c] for c in feat_imp.index]).set_index("feature").round(4).head(10))
save_table(feat_imp.assign(label=[FEATURE_LABELS[c] for c in feat_imp.index]), "step_e_permutation_importance")

s = feat_imp.sort_values("AUC drop")
plt.figure(figsize=(9, 6.5))
plt.barh([FEATURE_LABELS[c] for c in s.index], s["AUC drop"], xerr=s["std"], color=[RQ_COLORS[g] for g in s["RQ"]], edgecolor="black", capsize=2)
plt.xlabel(f"Drop in test AUC when the feature is shuffled (base AUC {base_auc:.3f})")
plt.title(f"Permutation importance: {best_name}")
handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black") for c in RQ_COLORS.values()]
plt.legend(handles, RQ_COLORS.keys(), fontsize=8, loc="lower right")
plt.tight_layout()
savefig("18_permutation_importance")

# %%
# RQ-level view: (a) shuffle the whole block, (b) retrain without the block (cross-validated AUC)
rows = []
cv_full = cross_validate_models(lambda est: clone(est), {best_name: tuned[best_name]}, X_train, y_train, seed=11).loc[best_name]
for g, cols in RQ_GROUPS.items():
    d, sd = perm_drop(cols, repeats=50)
    sub = [c for c in FEATURES if c not in cols]
    def make(est, sub=sub):
        e = clone(est)
        e.set_params(prep=build_preprocessor(sub))
        return e
    ab = cross_validate_models(make, {best_name: tuned[best_name]}, X_train[sub], y_train, seed=11).loc[best_name]
    rows.append({"RQ block": g, "Features": len(cols), "Shuffle: AUC drop": d, "std": sd,
                 "Without block: CV AUC": ab["AUC"], "Without block: CV F1": ab["F1"],
                 "AUC lost vs full model": cv_full["AUC"] - ab["AUC"]})
rq_imp = pd.DataFrame(rows).set_index("RQ block")
print(f"Full model cross-validated AUC {cv_full['AUC']:.4f}, F1 {cv_full['F1']:.4f}")
display(rq_imp.round(4))
save_table(rq_imp, "step_e_rq_block_importance")

# Each block ALONE (cross-validated)
alone = []
for g, cols in RQ_GROUPS.items():
    def make(est, cols=cols):
        e = clone(est)
        e.set_params(prep=build_preprocessor(cols))
        return e
    r = cross_validate_models(make, {best_name: tuned[best_name]}, X_train[cols], y_train, seed=11).loc[best_name]
    alone.append({"RQ block (used alone)": g, "CV AUC": r["AUC"], "CV F1": r["F1"], "CV Accuracy": r["Accuracy"]})
alone = pd.DataFrame(alone).set_index("RQ block (used alone)")
display(alone.round(4))
save_table(alone, "step_e_rq_block_alone")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
axes[0].barh(rq_imp.index[::-1], rq_imp["Shuffle: AUC drop"][::-1], color=[RQ_COLORS[g] for g in rq_imp.index[::-1]], edgecolor="black")
axes[0].set(title="Shuffle the block: AUC drop (test)", xlabel="AUC drop")
axes[1].barh(rq_imp.index[::-1], rq_imp["AUC lost vs full model"][::-1], color=[RQ_COLORS[g] for g in rq_imp.index[::-1]], edgecolor="black")
axes[1].set(title="Remove the block: AUC lost (CV)", xlabel="AUC lost"); axes[1].set_yticklabels([])
axes[2].barh(alone.index[::-1], alone["CV AUC"][::-1], color=[RQ_COLORS[g] for g in alone.index[::-1]], edgecolor="black")
axes[2].set(title="Block used alone: CV AUC", xlabel="AUC", xlim=(0.5, 1)); axes[2].set_yticklabels([])
plt.tight_layout()
savefig("19_rq_block_importance")

# %%
# Supervised importance (permutation) vs unsupervised PCA influence
cmp = pd.DataFrame({"Permutation AUC drop": feat_imp["AUC drop"], "PCA influence": pca_importance}).dropna()
rho, pval = spearmanr(cmp["Permutation AUC drop"], cmp["PCA influence"])
print(f"Spearman correlation between the two feature rankings: {rho:.2f} (p = {pval:.3f})")
plt.figure(figsize=(6.5, 5.2))
plt.scatter(cmp["PCA influence"] * 100, cmp["Permutation AUC drop"], c=[RQ_COLORS[rq_of[c]] for c in cmp.index], edgecolor="black", s=60)
for c, r_ in cmp.iterrows():
    if r_["Permutation AUC drop"] > 0.01 or r_["PCA influence"] > 0.08:
        plt.annotate(FEATURE_LABELS[c], (r_["PCA influence"] * 100, r_["Permutation AUC drop"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
plt.xlabel("PCA influence (% of retained variance)"); plt.ylabel("Permutation AUC drop")
plt.title(f"Variance structure vs predictive value (rho = {rho:.2f})")
plt.tight_layout()
savefig("20_pca_vs_permutation")

# %%
# Direction of association from standardised Logistic Regression coefficients (complements the descriptive RQ tables)
lr_final = clone(tuned["Logistic Regression"]) if not USE_PCA else preprocessed_pipeline(models["Logistic Regression"])
lr_final = lr_final.fit(X_train, y_train)
coef = pd.Series(lr_final.named_steps["model"].coef_[0], index=lr_final.named_steps["prep"].get_feature_names_out()).sort_values()
top = pd.concat([coef.head(8), coef.tail(8)])
plt.figure(figsize=(8, 6))
plt.barh(top.index, top.values, color=["#d9534f" if v > 0 else "#5bc0de" for v in top.values], edgecolor="black")
plt.axvline(0, color="black", lw=1)
plt.xlabel("Log-odds change for +1 SD (numeric) or for the category (0/1)")
plt.title("Logistic Regression: largest coefficients\n(red = towards Positive, blue = towards Negative)")
plt.tight_layout()
savefig("21_lr_coefficients")

# %% [markdown]
# ## 12. Export for Deployment
#
# The selected pipeline (and, for the app's comparison tab, all tuned pipelines) is refitted on **all 1,018 rows** with the hyper-parameters
# chosen above and saved with `joblib`. The reported metrics always come from the train/test procedure above, never from this refit.
# A JSON file stores the input schema (labels, ranges, categories) and the results shown in the app.

# %%
final_model = clone(tuned[best_name]).fit(X, y)
all_models = {n: clone(e).fit(X, y) for n, e in tuned.items()}
joblib.dump(final_model, MODEL_DIR / "best_model.joblib")
joblib.dump(all_models, MODEL_DIR / "all_models.joblib")

num_info = {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())} for c in NUMERIC_FEATURES}
num_info["temp_f"].update({"min": float(TEMP_LOW), "max": float(TEMP_HIGH)})     # Phase I analysis window
cat_info = {c: sorted(X[c].unique().tolist()) for c in NOMINAL_FEATURES}

meta = {
    "best_model": best_name, "representation": "PCA (90% variance)" if USE_PCA else "Preprocessed features (no PCA)",
    "best_params": {k: str(v) for k, v in best_params[best_name].items()},
    "features": FEATURES, "numeric": NUMERIC_FEATURES, "binary": BINARY_FEATURES, "nominal": NOMINAL_FEATURES,
    "labels": FEATURE_LABELS, "rq_groups": RQ_GROUPS, "numeric_info": num_info, "categories": cat_info,
    "temp_window": [TEMP_LOW, TEMP_HIGH], "n_rows": int(len(X)), "positive_share": float(y.mean()),
    "cv_metrics_best": {m: float(cv_D.loc[best_name, m]) for m in METRICS},
    "test_metrics_best": {m: float(tableTest.loc[best_name, m]) for m in METRICS},
    "pca": {"components_90": n90, "components_95": n95, "n_encoded": int(Z_train.shape[1])},
    "sklearn_version": sklearn.__version__, "seed": SEED,
}
(MODEL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2))

model_ready = X.copy(); model_ready["dengue_positive"] = y
model_ready.to_csv(PROC_DIR / "dengue_model_ready.csv", index=False)

# the app's "Results" tab reads these files
for nm, tb in {"cv_step_A": tableA, "cv_step_B": tableB, "cv_step_C": tableC, "cv_step_D": tableD, "test": tableTest}.items():
    tb.drop(columns=[c for c in tb.columns if c.endswith("_std")], errors="ignore").to_csv(TAB_DIR / f"app_{nm}.csv")

# reload test: the saved model must reproduce the in-memory predictions
reloaded = joblib.load(MODEL_DIR / "best_model.joblib")
assert np.allclose(reloaded.predict_proba(X.head(20)), final_model.predict_proba(X.head(20)))
print("Saved:", *[p.name for p in sorted(MODEL_DIR.iterdir())], sep="\n  ")
print("Selected model:", best_name, "|", meta["representation"])
print("Test metrics:", {k: round(v, 4) for k, v in meta["test_metrics_best"].items()})

# %% [markdown]
# ## 13. Discussion
#
# **Step A to Step B (preprocessing).** With almost no preparation, Gradient Boosting and Logistic Regression were already the best
# models (mean rank tied at 1.75). Preprocessing mattered mainly for the scale- and distance-based models: the SVM improved from AUC 0.975 to 0.995,
# F1 from 0.945 to 0.981 and RMSE from 0.234 to 0.133, and KNN and the neural network improved a little; tree-based models and Naive Bayes were
# unchanged. After preprocessing the SVM took first place. So preprocessing was *needed* for some model families and harmless for the others.
#
# **Step C (PCA).** 16 of the 26 encoded components are needed for 90% of the variance, which means the features are largely independent and
# PCA compresses them only slightly. Models on the PCA components were no better than on the full features (average AUC 0.982 vs 0.983), so
# PCA was **not** kept in the final model; it was used for understanding. PC1-PC3 are dominated by the exposure variables and appetite loss / fatigue, whereas the
# supervised analysis (Step E) shows the pain scores, symptoms and temperature carry the predictive signal. The two rankings are unrelated
# (Spearman rho about 0). This is an expected property of PCA: it follows variance, not the outcome. (The RQ4 share is also inflated because
# its categories become 11 of the 26 encoded columns.)
#
# **Step D (selection).** The tuned **SVM with an RBF kernel (C = 5, gamma = 0.05)** has the best mean rank on cross-validation
# (Accuracy 0.981, F1 0.985, AUC 0.995, MAE 0.038, MSE 0.016, RMSE 0.123). On the untouched test set it reached Accuracy 0.980, F1 0.984, AUC 0.995, MAE 0.040,
# MSE 0.017 and RMSE 0.130, against 0.618 accuracy for always predicting the majority class. Random Forest had the highest test AUC (0.998), but the gaps between the
# top models are small: the test set has 204 people, so one person is about 0.5 percentage points of accuracy, and the bootstrap interval for the
# SVM's accuracy is roughly 0.96 to 1.00. The ranking of the top 4-5 models should therefore be read as "similar", with the Decision Tree and Naive Bayes clearly weaker.
#
# **Back to the research questions (Step E).**
#
# | RQ | What Phase I showed | What the models add |
# |---|---|---|
# | RQ1 Fever | Duration similar; temperature 104 vs 102 °F | Temperature is the **single most important feature** (AUC drops 0.025 when shuffled); duration adds little. Fever alone gives CV AUC 0.92. |
# | RQ2 Symptoms | Appetite loss, fatigue, nausea higher in positive; abdominal pain, diarrhea higher in negative | Appetite loss, fatigue and abdominal pain are the most useful symptoms. The 8 symptoms alone give CV AUC 0.95. |
# | RQ3 Pain and vomiting | All scores and vomiting higher in positive | The **strongest block**: alone CV AUC 0.98; shuffling it costs 0.114 AUC; removing it costs the most (0.019). Muscle pain and headache lead. |
# | RQ4 Exposure | Positive share higher with a household case, stagnant water, previous infection | Used alone, the four exposure variables are **near chance** (CV AUC 0.53); shuffling them changes nothing. The group differences in Phase I are real in the sample but too small to separate individual participants. |
#
# Removing any single RQ block other than RQ3 costs under 0.005 AUC while each of RQ1, RQ2 and RQ3 can separate the groups well on its own: the blocks
# **carry overlapping information** (people with high pain scores also have higher temperature and more appetite loss). That is why single-feature importances are small and why
# block-level analysis is more informative here.
#
# ## 14. Conclusion and Limitations
#
# **Conclusion.** Eight classifiers were compared with MAE, MSE, RMSE, Accuracy, Precision, Recall, F1 and AUC. A tuned RBF-kernel SVM on standardised and one-hot-encoded RQ variables was selected
# (test accuracy 0.980, F1 0.984, AUC 0.995). Positive and negative participants in this survey are separated mainly by pain scores, then
# by the early symptoms and by maximum temperature, while the exposure factors of RQ4 add almost nothing at the individual level. The four research questions were answered with the
# same variables as in Phase I and no question was added.
#
# **Limitations**
# - **Unusually clean separation.** Accuracy near 98% from self-reported symptoms is higher than one would expect from symptoms alone, which overlap strongly with other fevers. Possible reasons that this data cannot rule out: participants knew their result
#   before answering, answers were shaped by diagnosis, or the survey was collected in a way that separates groups. The result describes **this dataset**; it is not evidence that dengue can be diagnosed from a questionnaire.
# - **Self-reported, unverified labels**; test type and timing are unknown (Phase I).
# - **Non-representative sample** (71% Dhaka, 75% male, 82% urban) and **no external validation set**; a single random split of 1,018 rows gives wide intervals.
# - **Missing temperature** is more common in the negative group (8 vs 4); median imputation assumes it is not informative.
# - **Redundant features:** importances are shared among correlated features, so a low individual importance does not mean "unrelated".
# - **Selection among close competitors:** the top models differ by less than the cross-validation noise; the SVM is the best by the stated rule, not demonstrably better than Random Forest or the MLP.
# - The probability threshold is fixed at 0.5 and no cost of false negatives is modelled. The deployed app is **educational and must not be used for medical decisions.**
#
# **Future work:** external data from other hospitals or years, laboratory-confirmed labels, calibration and threshold analysis, age/gender/district sub-group checks, and statistical tests with confidence intervals for the Phase I comparisons.
#
# ## References
#
# 1. World Health Organization. (2025). [Dengue and severe dengue: Fact sheet](https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue).
# 2. Hasan, M. N., Rahman, M., Uddin, M., et al. (2025). The 2023 fatal dengue outbreak in Bangladesh highlights a paradigm shift of geographical distribution of cases. *Epidemiology and Infection, 153*, e3. https://doi.org/10.1017/S0950268824001791
# 3. Naim, M. N. I., & Hasan, A. (2026). Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh (Version 1). Mendeley Data. https://doi.org/10.17632/t2h5528tc4.1 (CC BY 4.0)
# 4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
# 5. pandas, NumPy, SciPy, Matplotlib, seaborn, joblib and Streamlit documentation (tools used).

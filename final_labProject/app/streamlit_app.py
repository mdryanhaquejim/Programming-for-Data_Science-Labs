"""
Dengue symptom & exposure classifier: Streamlit app (Phase III: deployment).

Run from the project root:
    streamlit run app/streamlit_app.py

The app loads the model trained and exported by
notebooks/Dengue_End_to_End_Phase1_Phase2.ipynb (models/*.joblib and
models/model_metadata.json). It does not train anything itself.

EDUCATIONAL PROJECT ONLY: it is not a medical device and must not be used to
diagnose dengue or to make health decisions.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dengue_pipeline import FEATURES, prepare_single_input  # noqa: E402

MODEL_DIR, TAB_DIR, FIG_DIR = ROOT / "models", ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"

st.set_page_config(page_title="Dengue Symptom & Exposure Classifier", page_icon="🦟", layout="wide")


# --------------------------------------------------------------------------
# Loading (cached)
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    best = joblib.load(MODEL_DIR / "best_model.joblib")
    allm = joblib.load(MODEL_DIR / "all_models.joblib")
    return meta, best, allm


@st.cache_data
def load_table(name):
    path = TAB_DIR / f"{name}.csv"
    return pd.read_csv(path, index_col=0) if path.exists() else None


@st.cache_data
def load_reference():
    """Typical participant (median / most common value of the survey), used for the what-if view."""
    d = pd.read_csv(ROOT / "data" / "processed" / "dengue_model_ready.csv").drop(columns="dengue_positive")
    return {c: (float(d[c].median()) if c in meta["numeric"] else d[c].mode().iloc[0]) for c in FEATURES}


def show_figure(name, caption=None):
    p = FIG_DIR / f"{name}.png"
    if p.exists():
        st.image(str(p), caption=caption)
    else:
        st.info(f"Figure {name}.png not found. Run the notebook to create it.")


try:
    meta, best_model, all_models = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `notebooks/Dengue_End_to_End_Phase1_Phase2.ipynb` first "
             "(it creates the `models/` folder), then restart the app.")
    st.stop()

import sklearn  # noqa: E402
if sklearn.__version__ != meta.get("sklearn_version"):
    st.warning(f"Model was trained with scikit-learn {meta.get('sklearn_version')}, installed is {sklearn.__version__}. "
               "If loading or predictions fail, re-run the notebook to retrain.")

labels = meta["labels"]
REFERENCE = load_reference()

# --------------------------------------------------------------------------
# Header + sidebar
# --------------------------------------------------------------------------
st.title("🦟 Dengue Symptoms & Exposure: Model Explorer")
st.caption("BDS3106 Programming for Data Science · Final-Term Project · Phase II deployment")
st.warning("**Educational project, not a medical tool.** The model was trained on a self-reported survey of "
           f"{meta['n_rows']:,} participants in Bangladesh. It cannot diagnose dengue. If you have a high fever or "
           "warning signs, see a doctor or go to a hospital.", icon="⚠️")

with st.sidebar:
    st.header("Selected model")
    st.metric("Model", meta["best_model"])
    st.caption(f"Features: {meta['representation']}")
    st.caption("Parameters: " + ", ".join(f"{k} = {v}" for k, v in meta["best_params"].items()))
    st.subheader("Hold-out test results")
    t = meta["test_metrics_best"]
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{t['Accuracy']:.3f}")
    c2.metric("F1", f"{t['F1']:.3f}")
    c1.metric("AUC", f"{t['AUC']:.3f}")
    c2.metric("RMSE", f"{t['RMSE']:.3f}")
    st.caption("Test set = 204 participants never used for training, tuning or model selection.")

tab_pred, tab_models, tab_feat, tab_data, tab_about = st.tabs(
    ["🔮 Prediction", "📊 Model comparison", "🧭 Feature insights", "🗂️ Data & research questions", "ℹ️ About"])

# --------------------------------------------------------------------------
# Tab 1: prediction
# --------------------------------------------------------------------------
with tab_pred:
    st.subheader("Enter the participant's information")
    st.write("The inputs are exactly the variables behind research questions RQ1 to RQ4.")

    with st.form("input_form"):
        values = {}
        ninfo = meta["numeric_info"]

        st.markdown("**RQ1: Fever**")
        c1, c2 = st.columns(2)
        values["fever_days"] = c1.slider(labels["fever_days"], 0, int(ninfo["fever_days"]["max"]),
                                         int(ninfo["fever_days"]["median"]))
        lo_t, hi_t = int(ninfo["temp_f"]["min"]), int(ninfo["temp_f"]["max"])
        values["temp_f"] = c2.slider(labels["temp_f"], lo_t, hi_t, int(np.clip(ninfo["temp_f"]["median"], lo_t, hi_t)),
                                     help=f"The model was trained on temperatures from {lo_t} to {hi_t} °F.")

        st.markdown("**RQ2: Early symptoms**")
        cols = st.columns(4)
        for i, c in enumerate(meta["binary"]):
            values[c] = int(cols[i % 4].checkbox(labels[c], value=bool(REFERENCE[c])))

        st.markdown("**RQ3: Pain scores (0 = none, 10 = severe) and vomiting**")
        c1, c2, c3 = st.columns(3)
        for i, c in enumerate(["headache_severity", "retro_orbital_pain", "muscle_pain", "joint_pain"]):
            values[c] = [c1, c2, c3, c1][i].slider(labels[c], 0, 10, int(ninfo[c]["median"]))
        values["vomiting_per_day"] = c2.slider(labels["vomiting_per_day"], 0, int(ninfo["vomiting_per_day"]["max"]),
                                               int(ninfo["vomiting_per_day"]["median"]))

        st.markdown("**RQ4: Exposure factors**")
        c1, c2, c3, c4 = st.columns(4)
        for col_ui, c in zip([c1, c2, c3, c4], meta["nominal"]):
            options = meta["categories"][c]
            default = options.index(REFERENCE[c]) if REFERENCE[c] in options else 0
            values[c] = col_ui.selectbox(labels[c], options, index=default)

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = prepare_single_input(values)
        prob = float(best_model.predict_proba(row)[0, 1])
        label = "Positive" if prob >= 0.5 else "Negative"

        st.markdown("---")
        left, right = st.columns([1, 2])
        with left:
            st.metric("Estimated probability of 'Dengue Positive'", f"{prob:.1%}")
            st.progress(min(max(prob, 0.0), 1.0))
            (st.error if label == "Positive" else st.success)(f"Model output: **{label}** (threshold 0.5)")
            st.caption("This is the pattern the model learned from the survey, not a diagnosis. "
                       "A 'Negative' output does not rule out dengue.")
        with right:
            st.markdown("**What-if by research question** (approximate)")
            st.caption("Each block of inputs is replaced by the typical survey participant's values; the bar shows how "
                       "the probability would change. It describes this model, not causes.")
            rows = []
            for g, cols_ in meta["rq_groups"].items():
                alt = {**values, **{c: REFERENCE[c] for c in cols_}}
                p_alt = float(best_model.predict_proba(prepare_single_input(alt))[0, 1])
                rows.append({"RQ block": g, "Change if replaced by typical values (percentage points)": (p_alt - prob) * 100})
            st.bar_chart(pd.DataFrame(rows).set_index("RQ block"))

        with st.expander("Do the other seven models agree?"):
            preds = pd.DataFrame({"Model": list(all_models),
                                  "P(Positive)": [float(m.predict_proba(row)[0, 1]) for m in all_models.values()]})
            preds["Output"] = np.where(preds["P(Positive)"] >= 0.5, "Positive", "Negative")
            st.dataframe(preds.set_index("Model").style.format({"P(Positive)": "{:.1%}"}))
        if values["temp_f"] in (lo_t, hi_t):
            st.caption("Temperature is at the edge of the range the model saw during training.")

# --------------------------------------------------------------------------
# Tab 2: model comparison
# --------------------------------------------------------------------------
with tab_models:
    st.subheader("Eight models, four stages, one selection rule")
    st.write("All stage tables use repeated 5-fold cross-validation on the training set (mean of 10 folds). "
             "Lower is better for MAE, MSE and RMSE; higher is better for the other metrics. "
             "Mean rank = average rank on Accuracy, F1, AUC and RMSE.")
    stages = {"Step A: minimal preparation": "app_cv_step_A", "Step B: after preprocessing": "app_cv_step_B",
              "Step C: PCA (90% variance)": "app_cv_step_C", "Step D: tuned models": "app_cv_step_D"}
    choice = st.radio("Stage", list(stages), horizontal=True)
    tbl = load_table(stages[choice])
    if tbl is not None:
        fmt = {c: "{:.4f}" for c in tbl.select_dtypes("number").columns if c != "Mean rank"}
        st.dataframe(tbl.style.format(fmt).highlight_max(subset=[c for c in ["Accuracy", "F1", "AUC"] if c in tbl], color="#d8f0d8")
                     .highlight_min(subset=[c for c in ["MAE", "MSE", "RMSE"] if c in tbl], color="#d8f0d8"))
    st.subheader("Final comparison on the untouched test set")
    test_tbl = load_table("app_test")
    if test_tbl is not None:
        st.dataframe(test_tbl.style.format("{:.4f}"))
    c1, c2 = st.columns(2)
    with c1:
        show_figure("11_preprocessing_effect", "Effect of preprocessing")
        show_figure("16_stepD_tuned", "Tuned models")
    with c2:
        show_figure("17_roc_confusion", "ROC curves and confusion matrix (test set)")
    st.info(f"**Selected: {meta['best_model']}**. It has the best mean rank on cross-validation. Differences to the next models "
            "are small compared with the test-set uncertainty, so several models perform similarly.")

# --------------------------------------------------------------------------
# Tab 3: feature insights
# --------------------------------------------------------------------------
with tab_feat:
    st.subheader("Which features matter?")
    st.write("Two views are combined: **PCA** (unsupervised, which features dominate the variance of the data) and "
             "**permutation importance** (supervised, how much the selected model needs each feature).")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("12_pca_scree_scatter", "PCA: explained variance and first two components")
        show_figure("14_pca_feature_influence", "PCA influence per feature and per RQ block")
    with c2:
        show_figure("18_permutation_importance", "Permutation importance of the selected model")
        show_figure("19_rq_block_importance", "Importance of each RQ block")
    rq_tbl = load_table("step_e_rq_block_importance")
    if rq_tbl is not None:
        st.markdown("**RQ blocks, summary**")
        st.dataframe(rq_tbl.style.format({c: "{:.4f}" for c in rq_tbl.columns if c != "Features"}))
    alone = load_table("step_e_rq_block_alone")
    if alone is not None:
        st.markdown("**Each RQ block used alone (cross-validated)**")
        st.dataframe(alone.style.format("{:.4f}"))
    st.caption("PCA and the supervised ranking disagree on purpose: exposure variables dominate the variance structure but add almost "
               "nothing to prediction, while pain scores, symptoms and temperature drive the predictions.")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("20_pca_vs_permutation")
    with c2:
        show_figure("21_lr_coefficients")

# --------------------------------------------------------------------------
# Tab 4: data & RQs
# --------------------------------------------------------------------------
with tab_data:
    st.subheader("Phase I: the four research questions")
    clean_path = ROOT / "data" / "Dengue_working_copy.csv"
    rq = st.selectbox("Research question", [
        "RQ1: Fever duration and maximum temperature", "RQ2: Early symptoms",
        "RQ3: Pain scores and vomiting", "RQ4: Exposure factors"])
    figs = {"RQ1": "05_rq1_fever", "RQ2": "06_rq2_symptoms", "RQ3": "07_rq3_pain_vomiting", "RQ4": "08_rq4_exposure"}
    show_figure(figs[rq[:3]])
    if clean_path.exists():
        data = pd.read_csv(clean_path)
        if rq.startswith("RQ1"):
            st.dataframe(data[data["temp_f"].between(*meta["temp_window"])].groupby("outcome")[["fever_days", "temp_f"]]
                         .agg(["count", "median", "mean"]).round(2))
        elif rq.startswith("RQ3"):
            st.dataframe(data.groupby("outcome")[["headache_severity", "retro_orbital_pain", "muscle_pain", "joint_pain",
                                                  "vomiting_per_day"]].median())
        with st.expander("Preview of the cleaned dataset"):
            st.dataframe(data.head(50))
    st.caption("Descriptive comparisons within this sample; no causal claim and no estimate of prevalence in Bangladesh.")

# --------------------------------------------------------------------------
# Tab 5: about
# --------------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(f"""
**Pipeline.** Phase I (data understanding, cleaning, descriptive analysis of RQ1 to RQ4) → Phase II (8 machine-learning
models, preprocessing check, PCA, tuning, evaluation with MAE / MSE / RMSE / Accuracy / F1 / AUC, interpretation) → this app.

**Data.** Naim, M. N. I., & Hasan, A. (2026). *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset
from Bangladesh*. Mendeley Data, V1. doi:10.17632/t2h5528tc4.1 (CC BY 4.0).

**Model.** {meta['best_model']} with parameters {meta['best_params']}; features: {meta['representation']}. The deployed model is
refitted on all {meta['n_rows']:,} rows; the reported scores come from the training/test procedure in the notebook.

**Limitations.**
- Self-reported symptoms and unverified test results; the sample is mostly urban, male and from Dhaka.
- The scores are unusually high for a symptom questionnaire. Participants may have known their result when answering, so the
  scores should not be expected to carry over to real patients.
- No external validation. The model is not calibrated for clinical use and the 0.5 threshold ignores the cost of missed cases.
""")

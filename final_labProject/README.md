# Dengue Symptoms, Fever and Exposure Factors: End-to-End Project

BDS3106 Programming for Data Science · Phase I (Mid-Term) + Phase II (Final-Term) + Streamlit deployment

Research questions (unchanged from Phase I): **RQ1** fever duration and temperature · **RQ2** early symptoms ·
**RQ3** pain scores and vomiting · **RQ4** exposure factors. Phase II adds machine-learning models to answer
these same questions; no new question was added.

## Folder structure
```
data/raw/Dengue_Raw_Research_Data_v1.csv      raw survey data (Mendeley Data, CC BY 4.0)
data/Dengue_working_copy.csv                  cleaned copy (Phase I)
data/processed/dengue_model_ready.csv         19 model features + outcome (Phase II)
notebooks/Dengue_End_to_End_Phase1_Phase2.ipynb   MAIN FILE: whole project, executed, with outputs
notebooks/dengue_end_to_end.py                same code as a plain script (cell markers "# %%")
src/dengue_pipeline.py                        shared code: cleaning, features, models, pipelines, metrics
models/                                       best_model.joblib, all_models.joblib, model_metadata.json
outputs/figures/, outputs/tables/             every chart and result table (also used by the app)
app/streamlit_app.py                          Phase III: web app
report/Dengue_Midterm_Project_Report.pdf      Phase I report
```

## Run it
```bash
pip install -r requirements.txt
# 1) (re)build everything: cleaning, 8 models, preprocessing, PCA, tuning, evaluation, export (about 4-5 minutes)
jupyter nbconvert --to notebook --execute --inplace notebooks/Dengue_End_to_End_Phase1_Phase2.ipynb
#    or: open the notebook and "Run All"; or:  python notebooks/dengue_end_to_end.py   (from the project root)
# 2) start the web app
streamlit run app/streamlit_app.py
```
Everything is seeded (`SEED = 42`), so results are reproducible.

## Phase II workflow (as in the notebook)
| Step | What | Result (cross-validated, training set) |
|---|---|---|
| A | 8 models on minimally prepared data | best: Gradient Boosting / Logistic Regression |
| B | Preprocessing check: scaling, temperature cleaning + imputation, one-hot | SVM improves most (AUC 0.975 → 0.995); trees unchanged |
| C | PCA: scree, loadings, models on components | 16 of 26 components for 90% variance; no model gain, kept for interpretation |
| D | `GridSearchCV` for every model, rank by Accuracy / F1 / AUC / RMSE | **SVM (RBF), C = 5, gamma = 0.05** |
| E | Permutation importance, RQ-block shuffle / removal / used alone | pain scores strongest, exposure factors near chance |

Hold-out test set (204 people): Accuracy 0.980, F1 0.984, AUC 0.995, MAE 0.040, MSE 0.017, RMSE 0.130
(majority-class reference: accuracy 0.618, AUC 0.500).

MAE, MSE and RMSE compare the **predicted probability** of "Positive" with the true 0/1 label (MSE = Brier score).

## Deploy the app online (Streamlit Community Cloud)
Push this folder to GitHub (keep `models/`, `outputs/`, `data/`, `src/`), create a new app at share.streamlit.io, set the
main file to `app/streamlit_app.py`. If the cloud installs a different scikit-learn version, re-run the notebook there or pin the version in `requirements.txt`.

## Important
The scores are unusually high for a symptom questionnaire (self-reported data, participants may have known their result). The app is for
learning only and **must not be used to diagnose dengue or guide medical decisions.**

Data: Naim, M. N. I., & Hasan, A. (2026). *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh*, Mendeley Data V1, doi:10.17632/t2h5528tc4.1 (CC BY 4.0).

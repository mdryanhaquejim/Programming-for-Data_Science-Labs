# Dengue Screening Analysis Using SVM

**Course:** BDS3106 Programming for Data Science  
**Project:** Phase I (Mid-Term) + Phase II (SVM Lab Tasks)  
**Dataset:** *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh*  
**Dataset DOI:** https://doi.org/10.17632/t2h5528tc4.1

---

## 1. 🎯 Goal — What does this project do?

This project explores how fever characteristics, early symptoms, pain scores, and reported exposure factors differ between dengue-positive and dengue-negative survey participants in Bangladesh. It then applies a **Support Vector Machine (SVM) with an RBF kernel** to classify the recorded dengue outcome.

The project has two connected phases:

- **Phase I:** Data loading, exploratory data analysis, data cleaning, and descriptive analysis of four research questions.
- **Phase II:** SVM modelling and an experiment comparing model performance before and after additional preprocessing.

The Phase II work addresses the three lab tasks:

1. Apply SVM to the cleaned midterm dataset.
2. Explore additional preprocessing techniques to improve performance.
3. Evaluate and compare performance before and after preprocessing.

**Scope note:** This is an academic experiment using a survey dataset. The model is not a clinically validated diagnostic system and must not be used to make medical decisions.

### Phase I research questions

- **RQ1:** How do fever duration and maximum temperature differ between the two outcome groups?
- **RQ2:** Which of the eight early symptoms show the largest difference in frequency between the groups?
- **RQ3:** How do the four pain scores and daily vomiting episodes differ between the groups?
- **RQ4:** How does the dengue-positive proportion vary with household exposure, stagnant water, area type, and previous dengue infection?

---

## 2. 📊 Dataset — What data did this project use?

The notebook expects **1,018 participant records** in the raw CSV file. The target variable, `outcome`, is derived from `dengue_result`:

- `Positive` → `1`
- `Negative` → `0`

The target is used for prediction and is not included as an input feature.

### Model input features

| Feature group | Variables |
|---|---|
| Numeric | `fever_days`, `temp_f`, `headache_severity`, `retro_orbital_pain`, `muscle_pain`, `joint_pain`, `vomiting_per_day` |
| Binary symptoms | `early_nausea`, `early_rash`, `early_bleeding`, `early_abdominal_pain`, `early_fatigue`, `early_appetite_loss`, `early_chills`, `early_diarrhea` |
| Nominal categories | `household_dengue_exposure_14d`, `stagnant_water`, `ever_dengue`, `area_type` |

Demographic and district variables are included in Phase I exploration and cleaning, but are not part of the Phase II model feature list.

### Raw data location

The notebook is configured to load:

```text
C:\Users\User\Desktop\Final_Lab_1ML_Model\data\raw\Dengue_Raw_Research_Data_v1.csv
```

**Important:** Keep the CSV filename as `Dengue_Raw_Research_Data_v1.csv`, or update `RAW_PATH` in the notebook setup cell to match your actual filename.

---

## 3. ⚙️ Steps — How does the project work?

### Step 1: Load and explore the data

The notebook loads the CSV using `pd.read_csv()` and examines the dataset structure, data types, descriptive statistics, category frequencies, distributions, and relationships between numeric variables.

### Step 2: Clean the data

The raw data is preserved separately. A working copy is prepared by:

- Trimming extra spaces in district names.
- Standardizing the district spelling variants handled in the notebook.
- Creating `outcome` from `dengue_result`.
- Converting `max_temperature_f` into numeric `temp_f` values.
- Retaining all participant rows; no rows are removed.

The cleaned working copy is saved as `data/processed/Dengue_working_copy.csv`.

### Step 3: Complete the Phase I analysis

The notebook performs descriptive analysis for RQ1–RQ4, comparing dengue-positive and dengue-negative groups using summaries and visualizations.

### Step 4: Train the baseline SVM

- Model: SVM with an RBF kernel.
- Split: Stratified 80% training and 20% testing.
- Random state: `42`.
- Baseline preparation: median imputation for missing numeric values.
- Numeric features are not standardized in the baseline.
- Nominal categories are represented using category codes.
- The additional temperature validity-window treatment is not applied to the baseline feature frame.

This baseline provides a reference for measuring the effect of additional preprocessing.

### Step 5: Apply additional preprocessing

The second SVM pipeline applies:

| Technique | Purpose |
|---|---|
| Median imputation | Fills missing numeric values. |
| `StandardScaler` | Standardizes numeric features because SVM is sensitive to feature scales. |
| `OneHotEncoder(handle_unknown="ignore")` | Encodes nominal categories without implying a numeric order. |
| Binary feature preservation | Keeps binary symptom features in their existing 0/1 representation. |
| Temperature validity handling | Treats values outside 99–106 °F as missing, then imputes them. |

The preprocessing steps are placed inside the scikit-learn pipeline so that transformations are fitted within each training fold, helping prevent data leakage during cross-validation.

### Step 6: Evaluate both SVM pipelines

Both pipelines use the same stratified train/test split and evaluation procedure:

- **Cross-validation:** Repeated Stratified 5-Fold Cross-Validation with 2 repeats (10 validation folds).
- **Test evaluation:** The same held-out 20% test set.
- **Classification metrics:** Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- **Probability-error metrics:** MAE, MSE, and RMSE, calculated from predicted probabilities.

---

## 4. 📈 Results — What did the project achieve?

The following are the recorded results from the notebook. Cross-validation values are the mean across the repeated folds. Test-set values are from the held-out 20% test split.

### Cross-validation results

| Metric | Baseline SVM | SVM after preprocessing |
|---|---:|---:|
| Accuracy | 0.9337 | **0.9761** |
| Precision | 0.9767 | **0.9784** |
| Recall | 0.9147 | **0.9832** |
| F1-score | 0.9445 | **0.9807** |
| ROC-AUC | 0.9752 | **0.9947** |
| MAE | 0.1085 | **0.0385** |
| MSE | 0.0556 | **0.0184** |
| RMSE | 0.2343 | **0.1330** |

### Held-out test results

| Metric | Baseline SVM | SVM after preprocessing |
|---|---:|---:|
| Accuracy | 0.8971 | **0.9755** |
| Precision | 0.9412 | **0.9919** |
| Recall | 0.8889 | **0.9683** |
| F1-score | 0.9143 | **0.9799** |
| ROC-AUC | 0.9380 | **0.9958** |
| MAE | 0.1357 | **0.0397** |
| MSE | 0.0844 | **0.0176** |
| RMSE | 0.2905 | **0.1326** |

### Key findings

- Test accuracy increased from **89.71% to 97.55%** after additional preprocessing.
- Test recall increased from **88.89% to 96.83%**.
- Test ROC-AUC increased from **0.9380 to 0.9958**.
- MAE, MSE, and RMSE decreased, indicating lower probability errors in this evaluation.

Overall, the preprocessed SVM performed better than the baseline SVM on this dataset and the selected test split. Since several preprocessing techniques were applied together, this experiment does not isolate the individual contribution of each technique.

### Generated outputs

After running the notebook, the project saves:

- **Processed data:** `data/processed/Dengue_working_copy.csv`
- **Tables:** `outputs/tables/`
  - `stepA_svm_baseline_cv.csv`
  - `stepB_svm_preprocessed_cv.csv`
  - `svm_before_after_preprocessing.csv`
  - `svm_test_set_comparison.csv`
- **Figures:** `outputs/figures/`
  - `11_svm_preprocessing_comparison.png`
  - `12_svm_roc_confusion.png`
- **Models:** `models/`

---

## 5. ▶️ How to Run — How can someone try this project?

### Requirements

- Python 3.10 or later
- Jupyter Notebook or JupyterLab

### Install the required libraries

Open Command Prompt or Anaconda Prompt and run:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn joblib jupyter
```

### Run the notebook

1. Download or clone the project repository.
2. Place `Dengue_Raw_Research_Data_v1.csv` inside the `data/raw/` folder.
3. Confirm that the raw CSV path and filename match the notebook's `RAW_PATH`.
4. Open Command Prompt or Anaconda Prompt in the project folder.
5. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

6. Open the project notebook:

   ```text
   notebooks/Dengue_End_to_End_Phase1_Phase2_ReadCSV.ipynb
   ```

7. Run the notebook cells from top to bottom.

The notebook uses `pd.read_csv()` to load the dataset. **Streamlit or web-app deployment is not required.**

### Expected project structure

```text
Final_Lab_1ML_Model/
│
├── data/
│   ├── raw/
│   │   └── Dengue_Raw_Research_Data_v1.csv
│   └── processed/
│       └── Dengue_working_copy.csv
│
├── notebooks/
│   └── Dengue_End_to_End_Phase1_Phase2_ReadCSV.ipynb
│
├── outputs/
│   ├── figures/
│   └── tables/
│
├── models/
│
└── README.md
```

The notebook creates the processed-data, output, and model directories when needed.

---

## Limitations

- The results describe performance on this survey dataset and should not be interpreted as evidence of clinical diagnostic accuracy.
- Survey labels are not independently clinically verified in this project.
- The sample may not represent the wider population.
- Evaluation uses one held-out train/test split; independent external validation has not been performed.
- The combined preprocessing experiment does not identify the separate effect of each preprocessing technique.

## Conclusion

This project combines descriptive dengue-related data analysis with an RBF-kernel SVM classification experiment. The comparison indicates that the additional preprocessing pipeline improved the measured cross-validation and held-out test performance relative to the baseline SVM. Further testing on independent data would be needed before drawing conclusions about performance beyond this dataset.

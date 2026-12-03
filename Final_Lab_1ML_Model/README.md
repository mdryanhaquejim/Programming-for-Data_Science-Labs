# Dengue Symptoms, Fever and Exposure Factors: Phase I + SVM Lab

**Course:** BDS3106 Programming for Data Science  
**Project:** Dengue Symptoms, Fever and Exposure Factors Among Survey Participants in Bangladesh

This project retains the original Phase I workflow and research questions. Phase II is reduced to **one machine-learning model: Support Vector Machine (SVM)**, following the post-Phase-1 lab tasks. Other classifiers, PCA model comparison, model-zoo tuning and Streamlit deployment are not included in this updated notebook.

## Lab tasks

1. Apply an SVM model to the cleaned midterm dataset.
2. Explore additional preprocessing techniques that may improve SVM performance.
3. Evaluate and compare SVM performance before and after additional preprocessing.

## Notebook workflow

| Section | Implementation |
|---|---|
| Phase I | Problem and research questions, data loading, data understanding, EDA, cleaning and RQ1–RQ4 descriptive analysis |
| Phase II – Step A | Baseline RBF-kernel SVM with minimal preparation |
| Phase II – Step B | Additional preprocessing: median imputation, numeric feature standardisation, one-hot encoding of nominal categories and temperature-range handling |
| Phase II – Step C | Cross-validation comparison before and after preprocessing |
| Phase II – Step D | Test-set evaluation using the same held-out test split |
| Phase II – Step E | ROC curve, confusion matrix, classification report and discussion |

Only SVM is used in Phase II. Both pipelines use the same SVM model type, data split and evaluation metrics.

## Folder structure

```text
final_labProject/
├── data/
│   ├── raw/
│   │   └── Dengue_Raw_Research_Data_v1.csv
│   ├── processed/
│   └── Dengue_working_copy.csv
├── notebooks/
│   └── Dengue_End_to_End_Phase1_SVM_Lab.ipynb
├── outputs/
│   ├── figures/
│   └── tables/
├── report/
│   └── Dengue_Midterm_Project_Report.pdf
├── requirements.txt
└── README.md
```

The notebook loads the raw CSV with `pandas.read_csv()` from this Windows folder:

```text
C:\Users\User\Desktop\Final_Lab_1ML_Model\data\raw\Dengue_Raw_Research_Data_v1.csv
```

The folder path is set in the notebook setup cell using `RAW_DIR`, and the filename is appended using `RAW_PATH`. If your CSV has a different filename, update only that filename in the same setup cell. The loader itself uses `pd.read_csv(RAW_PATH)`.

## Run the notebook

From the project root:

```bash
pip install -r requirements.txt
jupyter notebook
```

Open `notebooks/Dengue_End_to_End_Phase1_SVM_Lab.ipynb` and select **Kernel → Restart & Run All**.

If you move the project to another location, update `RAW_DIR` in the setup cell to point to the folder containing the raw CSV.

## Evaluation metrics

The notebook reports:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- MAE, MSE and RMSE calculated from predicted positive-class probabilities

For classification metrics, higher values indicate better performance. For MAE, MSE and RMSE, lower values indicate lower prediction error.

## Important interpretation note

The results describe model performance on this survey dataset only. The data are self-reported and the model has not been externally or clinically validated. It is intended for academic learning and **must not be used to diagnose dengue or guide medical decisions**.

## Dataset reference

Naim, M. N. I., & Hasan, A. (2026). *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh* (Version 1). Mendeley Data. https://doi.org/10.17632/t2h5528tc4.1

# Multi-disease model: Sarcoidosis vs Tuberculosis vs Lymphoma vs Other

## What it does
Given a patient's findings (yes / no / unknown), it gives a % for each disease (adding up to 100%).

## Method
Naive Bayes over yes/no findings, with expert starting values (m-estimate, weight = 10 cases),
equal starting chance for each disease. Tested with leave-one-out cross-validation.

## Files
- `data/raw/` – the three original files (TB, lymphoma, sarcoidosis)
- `build_combined.py` – merges them into `data/combined_cases.xlsx` (same findings, same coding)
- `config_multi.json` – diseases, findings, expert starting values
- `engine_multi.py` – the model
- `make_outputs_multi.py` – test + results workbook + charts -> `outputs/`
- `app_multi.py` – web demo

## Run
    pip install -r requirements.txt
    python build_combined.py
    python make_outputs_multi.py
    python export_multi.py      # writes outputs/model_multi.json for the website
    streamlit run app_multi.py

Research prototype for a student competition. Not a diagnostic tool.

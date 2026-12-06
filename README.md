# Sarcoidosis Likelihood Score (prototype)


# Website link > https://sarcscore.streamlit.app/

## Latest test (46 cases: 35 sarcoidosis, 11 look-alikes)
Leave-one-out test (each case scored by a model that never saw it):
AUC 0.69 · sarcoidosis caught 60% · look-alikes correctly cleared 64%.
Round 1 (30 cases): AUC 0.62 · 42% · 55%. Full report: `outputs/Test_Results.xlsx`.
Cases 29, 30, 31 and 50 repeat earlier patients and are excluded (`exclude_cases` in `config.json`).

## New: multi-disease model (Sarcoidosis vs TB vs Lymphoma)
See [`multi_disease/`](multi_disease/): 146 cases, Naive Bayes, leave-one-out accuracy 77%.
Results workbook and charts are in `multi_disease/outputs/`.

## What it does
1. Gives each symptom / finding points (-2 to 5): starts from clinical knowledge of how typical it is
   for sarcoidosis, then adjusted by the case sheet (how often it appears in sarcoidosis vs look-alike diseases).
2. Gives lab results points by how far they are outside the normal range (severity).
3. Adds the points and turns the total into a %: start at a base chance (10%), every 2 points doubles the odds.

## Files
- `data/cases.xlsx` – the cleaned cases (sheet "Clean cases")
- `config.json` – lab normal ranges, lab max points, starting points, base chance
- `engine.py` – the scoring logic
- `make_outputs.py` – poster numbers + charts -> `outputs/`
- `test_model.py` – leave-one-out test -> `outputs/Test_Results.xlsx` + `5_test_scores.png`
- `export_model.py` – writes `outputs/model.json` for the website
- `app.py` – web demo

## Run
    pip install -r requirements.txt
    python make_outputs.py
    python test_model.py
    python export_model.py
    streamlit run app.py

## Add more cases (next rounds)
Add rows to `data/cases.xlsx` (same columns), then run `python make_outputs.py`, `python test_model.py` and `python export_model.py` again.
Points, stats and charts all update.

## Change normal ranges
Edit the `labs` section of `config.json` (low / high / max_points).

## Put it online (free)
Push this folder to a GitHub repo -> share.streamlit.io -> New app -> pick the repo, file `app.py`.

Not a diagnostic tool. Research prototype for a student competition.


## Three-disease score (latest)

See [`three_disease/`](three_disease/): sarcoidosis, TB and lymphoma percentages adding up to 100, with all symptoms, labs and test results scored.

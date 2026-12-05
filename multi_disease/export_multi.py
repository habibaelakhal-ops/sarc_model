"""Exports outputs/model_multi.json for the website.
Run after make_outputs_multi.py:  python export_multi.py
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

import engine_multi as e

ROOT = Path(__file__).parent
df = e.load()
table = e.fit(df)
loo = e.leave_one_out(df)
C = e.CLASSES

results = []
for c in C:
    y, p = loo.Actual == c, loo.Predicted == c
    results.append({"disease": c, "cases": int(y.sum()),
                    "sensitivity": round(float((y & p).sum() / y.sum()), 4),
                    "specificity": round(float((~y & ~p).sum() / (~y).sum()), 4),
                    "auc": round(float(roc_auc_score(y, loo[f"P({c})"])), 3)})
cm = pd.crosstab(loo.Actual, loo.Predicted).reindex(index=C, columns=C, fill_value=0)

features = []
for f in e.CFG["features"]:
    t = table[f["id"]]
    features.append({"id": f["id"], "label": f["label"], "group": f["group"],
                     "p": {c: round(t[c]["p"], 4) for c in C},
                     "recorded": {c: t[c]["n"] for c in C},
                     "present_pct": {c: (round(t[c]["yes"] / t[c]["n"], 3) if t[c]["n"] else None) for c in C}})
pts = e.points(table)

vectors = [
    {"name": "Typical sarcoidosis", "input": {"cough": 1, "dyspnea": 1, "cxr_abnormal": 1, "ace_high": 1, "skin": 1, "tb_test_pos": 0}},
    {"name": "Typical TB", "input": {"fever_fatigue": 1, "night_sweats": 1, "weight_loss": 1, "cough": 1, "tb_test_pos": 1}},
    {"name": "Typical lymphoma", "input": {"lymph_nodes": 1, "spleen": 1, "night_sweats": 1, "weight_loss": 1, "ldh_high": 1}},
    {"name": "Nothing entered", "input": {}},
]
for v in vectors:
    pr, _ = e.predict(table, v["input"])
    v["expected_pct"] = {c: round(pr[c] * 100) for c in C}

model = {
    "version": str(date.today()),
    "classes": C,
    "colors": {"Sarcoidosis": "#257de0", "Tuberculosis": "#f47230", "Lymphoma": "#00b894", "Other": "#f2a600"},
    "class_prior": {c: round(1 / len(C), 4) for c in C},
    "method": "Naive Bayes over yes/no findings with expert starting values (m-estimate, weight 10 cases); equal starting chance per disease; leave-one-out cross-validation.",
    "thresholds": {"ace_high": 52, "esr_high": 20, "crp_high": 10, "anemia": 12, "ldh_high": 250, "wbc_high": 11},
    "features": features,
    "points": [{"finding": r["Finding"], **{c: float(r[c]) for c in C}} for _, r in pts.iterrows()],
    "results": {"cases": len(df), "accuracy": round(float((loo.Actual == loo.Predicted).mean()), 3),
                "balanced_accuracy": round(float(sum(r["sensitivity"] for r in results) / len(C)), 3),
                "per_disease": results,
                "confusion": {"rows_actual": C, "cols_predicted": C, "matrix": cm.values.tolist()}},
    "test_vectors": vectors,
    "warnings": [
        "Each disease's cases come mostly from its own spreadsheet; part of what separates them may be the file, not the disease.",
        "TB and lymphoma files have no unrecorded symptoms and the lymphoma labs are complete; values should be confirmed against the source papers.",
        "Some findings are recorded for only some diseases; there, rough expert starting values do the work.",
        "'Other' has only 11 mixed cases.",
    ],
    "disclaimer": "Research prototype. It ranks likely diseases among sarcoidosis, TB and lymphoma; it does not diagnose.",
}
out = ROOT / "outputs" / "model_multi.json"
out.write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved", out)
for v in vectors:
    print(v["name"], v["expected_pct"])

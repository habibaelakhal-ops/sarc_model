"""Exports everything the website needs into outputs/model.json.
Run after any change to the cases or config:  python export_model.py
"""
import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

import engine as e

GROUPS = {
    "General": ["Fever / fatigue", "Night sweats", "Weight loss", "Muscle pain", "Joint / back pain"],
    "Chest": ["Dry cough", "Shortness of breath", "Palpitations / heart block"],
    "Skin, nose & mouth": ["Skin lesions / itching", "Blocked nose", "Oral ulcers"],
    "Abdomen": ["Abdominal pain", "Chronic diarrhea", "Nausea / vomiting", "Jaundice",
                "Enlarged liver", "Enlarged spleen"],
    "Other": ["Enlarged lymph nodes", "Nerve pain / numbness", "Paralysis / weakness"],
    "Imaging & tests": ["Imaging: enlarged chest lymph nodes", "Imaging: lung nodules / infiltrates",
                        "Heart tests abnormal (ECG / echo / MRI)", "Liver tests abnormal"],
}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def pct(x):
    return None if pd.isna(x) else round(float(x), 3)


df = e.load_cases()
table, pretest, _ = e.train(df)
t = table.set_index("Finding")
sar = df[df.y == 1]
n_s = len(sar)

features = []
for g, items in GROUPS.items():
    for f in items:
        r = t.loc[f]
        features.append({"id": slug(f), "label": f, "group": g, "points": int(r["Points"]),
                         "pct_sarcoidosis": pct(r["% in sarcoidosis"]),
                         "pct_other": pct(r["% in other diseases"])})

labs = [{"id": slug(k), "label": k, **{kk: v[kk] for kk in ("unit", "low", "high", "direction", "max_points")}}
        for k, v in e.CONFIG["labs"].items()]

age = sar["Age (years)"].dropna()
dt = sar["Diagnostic time (months)"].dropna()
bins = pd.cut(age, [0, 18, 40, 60, 120], right=False, labels=["Under 18", "18-39", "40-59", "60+"])
freq = sorted(({"label": f, "count": int((sar[f] == "Yes").sum()), "out_of": n_s}
               for f in e.CONFIG["features"]), key=lambda x: -x["count"])

stats = {
    "total_cases": len(df), "sarcoidosis_cases": n_s, "other_cases": len(df) - n_s,
    "lookalike_diseases": sorted({d.strip().lower(): d.strip() for d in df[df.y == 0]["Final diagnosis"]}.values(),
                                 key=str.lower),
    "avg_age": round(float(age.mean()), 1), "age_min": float(age.min()), "age_max": float(age.max()),
    "age_groups": {k: int(v) for k, v in bins.value_counts().reindex(["Under 18", "18-39", "40-59", "60+"]).items()},
    "female": int((sar.Gender == "Female").sum()), "male": int((sar.Gender == "Male").sum()),
    "diagnostic_time_months": {"avg": round(float(dt.mean()), 1), "median": float(dt.median()),
                               "max": float(dt.max()), "values": sorted(float(x) for x in dt)},
    "most_frequent": freq,
}


def run(symptoms, labs_in):
    total, breakdown = e.score({"symptoms": {s: "Yes" for s in symptoms}, "labs": labs_in}, table)
    return {"input": {"symptoms": [slug(s) for s in symptoms], "labs": {slug(k): v for k, v in labs_in.items()}},
            "expected_total": total, "expected_probability_pct": round(e.probability(pretest, total) * 100)}


tests = [
    run([], {}),
    run(["Imaging: enlarged chest lymph nodes", "Dry cough", "Skin lesions / itching", "Joint / back pain"], {}),
    run(["Night sweats", "Weight loss"], {}),
    run(["Imaging: enlarged chest lymph nodes", "Dry cough", "Skin lesions / itching"], {"ACE": 110}),
    run(["Fever / fatigue"], {"ACE": 60, "Serum calcium": 11.2, "CRP": 4}),
    run(["Shortness of breath"], {"Lymphocyte count": 0.6, "LDH": 300}),
]

model = {
    "version": str(date.today()),
    "pretest_probability": pretest,
    "probability_cap": 0.99,
    "formula": "odds = p0/(1-p0) * 2^(total/2); probability = min(odds/(1+odds), 0.99)",
    "levels": [{"name": "Low", "min": 0, "max": 0.3}, {"name": "Moderate", "min": 0.3, "max": 0.6},
               {"name": "High", "min": 0.6, "max": 1.01}],
    "severity_tiers": e.CONFIG["severity_tiers"],
    "features": features,
    "labs": labs,
    "stats": stats,
    "test_vectors": tests,
    "disclaimer": "Research prototype for a student competition. It estimates a likelihood and does not "
                  "diagnose. Always confirm with a specialist and biopsy.",
    "next_step_text": "Suggested next step: rule out TB and lymphoma, then refer for chest CT and biopsy.",
}
out = Path(__file__).parent / "outputs" / "model.json"
out.write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved", out)
for tv in tests:
    print(tv["input"], tv["expected_total"], tv["expected_probability_pct"])

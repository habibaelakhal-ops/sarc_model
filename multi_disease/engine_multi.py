"""Multi-disease likelihood model: Sarcoidosis vs TB vs Lymphoma vs Other look-alikes.

Method: Naive Bayes over yes/no findings.
- For every disease and finding, the model learns how often the finding is present
  in that disease's cases ("Not recorded" cells are skipped, not counted as No).
- Each frequency is blended with a starting value (m-estimate): an expert estimate
  where one is given in config_multi.json, otherwise the average across all cases.
  This matters when a disease has few or no records for a finding.
- For a new patient, each disease starts from an equal chance; every finding that is
  present or absent multiplies each disease's odds; the result is normalised to 100%.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "config_multi.json").read_text(encoding="utf-8"))
CLASSES = CFG["classes"]
FEATURES = [f["id"] for f in CFG["features"]]
LABEL = {f["id"]: f["label"] for f in CFG["features"]}


def load(path=ROOT / "data" / "combined_cases.xlsx"):
    df = pd.read_excel(path, sheet_name="Combined cases")
    df = df[df["Use in model"] == "Yes"].reset_index(drop=True)
    return df


def fit(df, features=None):
    features = features or FEATURES
    m = CFG["prior_weight"]
    table = {}
    for f in features:
        col = df[f]
        rec = col.isin([0, 1])
        pooled = (col[rec] == 1).mean() if rec.any() else 0.5
        table[f] = {}
        for c in CLASSES:
            sub = col[(df["Class"] == c) & rec]
            yes, n = int((sub == 1).sum()), int(len(sub))
            prior = CFG["expert_priors"].get(f, {}).get(c, pooled)
            p = (yes + m * prior) / (n + m)
            table[f][c] = {"p": float(np.clip(p, 0.02, 0.98)), "yes": yes, "n": n, "prior": prior}
    return table


def predict(table, patient, class_prior=None):
    """patient: {feature_id: 1 or 0}; missing features are ignored."""
    class_prior = class_prior or {c: 1 / len(CLASSES) for c in CLASSES}
    logp = {c: math.log(class_prior[c]) for c in CLASSES}
    contrib = {c: [] for c in CLASSES}
    for f, v in patient.items():
        if f not in table or v not in (0, 1):
            continue
        for c in CLASSES:
            p = table[f][c]["p"]
            lp = math.log(p if v == 1 else 1 - p)
            logp[c] += lp
            contrib[c].append((f, v, lp))
    mx = max(logp.values())
    ex = {c: math.exp(logp[c] - mx) for c in CLASSES}
    s = sum(ex.values())
    return {c: ex[c] / s for c in CLASSES}, contrib


def points(table):
    """Per disease: how much each finding (if present) favours it vs the other diseases,
    on the same scale as before: +2 = twice as common, +4 = four times as common."""
    rows = []
    for f in table:
        r = {"Finding": LABEL[f]}
        for c in CLASSES:
            pc = table[f][c]["p"]
            po = np.mean([table[f][o]["p"] for o in CLASSES if o != c])
            r[c] = round(2 * math.log2(pc / po), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def row_patient(r, features=None):
    features = features or FEATURES
    return {f: int(r[f]) for f in features if r[f] in (0, 1)}


def leave_one_out(df, features=None):
    out = []
    for i in range(len(df)):
        tr = df.drop(index=i).reset_index(drop=True)
        tab = fit(tr, features)
        pr, _ = predict(tab, row_patient(df.iloc[i], features))
        best = max(pr, key=pr.get)
        out.append({"Case ID": df.loc[i, "Case ID"], "Source": df.loc[i, "Source"],
                    "Final diagnosis": df.loc[i, "Final diagnosis"], "Actual": df.loc[i, "Class"],
                    "Predicted": best, **{f"P({c})": round(pr[c], 3) for c in CLASSES}})
    return pd.DataFrame(out)

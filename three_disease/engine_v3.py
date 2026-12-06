"""Three-disease score (Sarcoidosis / Tuberculosis / Lymphoma).

Each finding the doctor marks (symptom present, lab outside the normal range, test result)
gives points to each disease. Points = log2 of how much more often the finding is seen
in that disease than on average across the three. The three totals are turned into
percentages that add up to 100. Normal / negative test results give no points.
Lab points are scaled by how far the value is outside the normal range (1/3, 2/3, full),
as in the original sarcoidosis score.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
CFG = json.load(open(HERE / 'config_v3.json'))
CLASSES = CFG['classes']
M = CFG['prior_weight']
CLIP = (0.02, 0.98)


def load():
    return pd.read_excel(HERE / 'data' / 'cases_v3.xlsx', sheet_name='Cases')


def lab_abnormal(lab, v):
    if pd.isna(v):
        return np.nan
    return float(v > lab['high']) if lab['abnormal'] == 'high' else float(v < lab['low'])


def lab_weight(lab, v):
    if lab['abnormal'] == 'high':
        if v <= lab['high']:
            return 0.0
        r = v / lab['high']
        steps = (1.5, 2.0)
    else:
        if v >= lab['low']:
            return 0.0
        r = lab['low'] / max(v, 1e-6)
        steps = (1.15, 1.35)
    if r <= steps[0]:
        return 1 / 3
    if r <= steps[1]:
        return 2 / 3
    return 1.0


def blend(yes, n, prior):
    return float(np.clip((yes + M * prior) / (n + M), *CLIP))


def fit(df):
    """Returns {feature_key: {'p': [per class], 'n': [...], 'yes': [...]}}."""
    t = {}
    for s in CFG['symptoms']:
        rec = []
        for ci, c in enumerate(CLASSES):
            v = df.loc[df.Class == c, s['id']].dropna()
            rec.append((int(v.sum()), len(v)))
        t[s['id']] = {'p': [blend(y, n, s['prior'][i]) for i, (y, n) in enumerate(rec)],
                      'yes': [y for y, _ in rec], 'n': [n for _, n in rec]}
    for lab in CFG['labs']:
        rec = []
        for c in CLASSES:
            v = df.loc[df.Class == c, f"lab_{lab['id']}"].dropna()
            ab = v.map(lambda x: lab_abnormal(lab, x))
            rec.append((int(ab.sum()), len(ab)))
        t[f"lab:{lab['id']}"] = {'p': [blend(y, n, lab['prior'][i]) for i, (y, n) in enumerate(rec)],
                                 'yes': [y for y, _ in rec], 'n': [n for _, n in rec]}
    for inv in CFG['investigations']:
        col = f"inv_{inv['id']}"
        tot = np.array([sum(o['prior'][i] for o in inv['options']) for i in range(len(CLASSES))])
        for o in inv['options']:
            rec = []
            for c in CLASSES:
                v = df.loc[df.Class == c, col].dropna() if col in df else pd.Series(dtype=object)
                rec.append((int((v == o['id']).sum()), len(v)))
            prior = [o['prior'][i] / tot[i] for i in range(len(CLASSES))]
            t[f"{inv['id']}:{o['id']}"] = {'p': [blend(y, n, prior[i]) for i, (y, n) in enumerate(rec)],
                                           'yes': [y for y, _ in rec], 'n': [n for _, n in rec], 'neutral': o['neutral']}
    for k, v in t.items():
        lp = np.log2(v['p'])
        pts = lp - lp.mean()
        v['points'] = [0.0, 0.0, 0.0] if v.get('neutral') else [round(float(x), 3) for x in pts]
    return t


def patient_from_row(r):
    """Findings present for a case row: list of (key, weight)."""
    out = []
    for s in CFG['symptoms']:
        if r.get(s['id']) == 1:
            out.append((s['id'], 1.0))
    for lab in CFG['labs']:
        v = r.get(f"lab_{lab['id']}")
        if v is not None and not pd.isna(v):
            w = lab_weight(lab, v)
            if w > 0:
                out.append((f"lab:{lab['id']}", w))
    for inv in CFG['investigations']:
        v = r.get(f"inv_{inv['id']}")
        if isinstance(v, str):
            out.append((f"{inv['id']}:{v}", 1.0))
    return out


def score(table, findings):
    S = np.zeros(len(CLASSES))
    rows = []
    for key, w in findings:
        pts = np.array(table[key]['points']) * w
        S += pts
        rows.append((key, w, pts))
    pr = 2.0 ** (S - S.max())
    pr = pr / pr.sum()
    return pr, S, rows


def leave_one_out(df, keep=lambda k: True):
    probs = []
    for i in range(len(df)):
        t = fit(df.drop(df.index[i]))
        f = [(k, w) for k, w in patient_from_row(df.iloc[i].to_dict()) if keep(k)]
        probs.append(score(t, f)[0])
    return np.array(probs)

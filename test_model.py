"""Tests the model on the case sheet and writes outputs/Test_Results.xlsx + outputs/5_test_scores.png.

Method: leave-one-out. Each case is scored by a version of the model built from the
other 29 cases, so no case is graded by a model that has already seen it.
Run:  python test_model.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import roc_auc_score

import engine as e

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
F = "Arial"
BLUE, RED, GREY = "2E6DA4", "C0504D", "D9D9D9"

df = e.load_cases()
p0 = e.CONFIG["pretest_probability"]
res = e.leave_one_out(df)
res["Probability"] = [e.probability(p0, s) for s in res.Score]
res["Recorded findings"] = df[e.CONFIG["features"]].isin(["Yes", "No"]).sum(axis=1).values
y = (res.Actual == "Sarcoidosis").astype(int).values
auc = roc_auc_score(y, res.Score)
rng_b = np.random.default_rng(0)
boots = []
for _ in range(2000):
    i = rng_b.integers(0, len(y), len(y))
    if 0 < y[i].sum() < len(i):
        boots.append(roc_auc_score(y[i], res.Score.values[i]))
auc_lo, auc_hi = np.percentile(boots, [2.5, 97.5])
n_dup = len(e.CONFIG["exclude_cases"])
n = len(res)
n_feat = len(e.CONFIG["features"])

wb = Workbook()
ws = wb.active
ws.title = "Per-case results"
hdr = ["Case #", "Final diagnosis", "Actual", "Score (points)", "Likelihood %", "Flagged (≥30%)?",
       "Correct?", "Findings recorded (of %d)" % n_feat]
ws.append(hdr)
for i, r in res.iterrows():
    row = i + 2
    ws.append([int(r["Case #"]), r["Final diagnosis"], r["Actual"], int(r.Score), round(r.Probability, 3),
               f'=IF(E{row}>=Summary!$B$4,"Sarcoidosis","Other")', f'=IF(F{row}=C{row},"Yes","No")',
               int(r["Recorded findings"])])
    ws.cell(row, 5).number_format = "0%"
last = n + 1
for c in ws[1]:
    c.font = Font(name=F, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=BLUE)
    c.alignment = Alignment(wrap_text=True, vertical="center")
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.font = Font(name=F)
for col, w in zip("ABCDEFGH", (8, 52, 13, 10, 11, 13, 10, 14)):
    ws.column_dimensions[col].width = w
ws.freeze_panes = "A2"

s = wb.create_sheet("Summary", 0)
C = f"'Per-case results'!$C$2:$C${last}"
Fl = f"'Per-case results'!$F$2:$F${last}"
G = f"'Per-case results'!$G$2:$G${last}"
D = f"'Per-case results'!$D$2:$D${last}"
H = f"'Per-case results'!$H$2:$H${last}"
rows = [
    ("Sarcoidosis model – test results", None, None),
    ("Test method", "Leave-one-out: each case scored by a model built from the other cases (never seen it)", None),
    ("Cases tested", f"=COUNTA({C})", None),
    ("Flag threshold (likelihood)", 0.3, "Patients at or above this are flagged as 'likely sarcoidosis' (Moderate/High)"),
    (None, None, None),
    ("Main results", None, None),
    ("Accuracy", f'=COUNTIF({G},"Yes")/B3', "Share of all cases the model classified correctly"),
    ("Sensitivity (sarcoidosis caught)", f'=COUNTIFS({C},"Sarcoidosis",{Fl},"Sarcoidosis")/COUNTIF({C},"Sarcoidosis")',
     "Of the real sarcoidosis cases, how many were flagged"),
    ("Specificity (look-alikes cleared)", f'=COUNTIFS({C},"Other",{Fl},"Other")/COUNTIF({C},"Other")',
     "Of the look-alike diseases, how many were correctly not flagged"),
    ("AUC (ranking ability)", round(auc, 2),
     "Chance a sarcoidosis case scores higher than a look-alike case. 0.5 = random, 1.0 = perfect"),
    ("AUC 95% range", f"{auc_lo:.2f} – {auc_hi:.2f}", "Wide because there are only a few look-alike cases"),
    ("Average score – sarcoidosis", f'=AVERAGEIF({C},"Sarcoidosis",{D})', None),
    ("Average score – look-alikes", f'=AVERAGEIF({C},"Other",{D})', None),
    (None, None, None),
    ("Confusion matrix", "Flagged sarcoidosis", "Not flagged"),
    ("Actually sarcoidosis", f'=COUNTIFS({C},"Sarcoidosis",{Fl},"Sarcoidosis")', f'=COUNTIFS({C},"Sarcoidosis",{Fl},"Other")'),
    ("Actually look-alike disease", f'=COUNTIFS({C},"Other",{Fl},"Sarcoidosis")', f'=COUNTIFS({C},"Other",{Fl},"Other")'),
    (None, None, None),
    ("Why the numbers are limited", None, None),
    ("Average findings recorded per case", f"=AVERAGE({H})", f"out of {n_feat}. Most case reports only describe the unusual organ, the rest is 'not checked'"),
    ("Cases with any lab number", int(df[[v["column"] for v in e.CONFIG["labs"].values() if v["column"]]].notna().any(axis=1).sum()),
     f"out of {n}. Lab scoring is built in but most reports give no lab numbers"),
    ("Duplicates removed", n_dup, "Cases " + ", ".join(str(x) for x in e.CONFIG["exclude_cases"]) + " were repeats of earlier patients"),
    ("Look-alike cases", "Chosen because they mimic sarcoidosis", "TB, lymphoma, cardiomyopathy: the hardest possible test"),
    ("Dataset", f"{n} published case reports ({int(y.sum())} sarcoidosis, {n - int(y.sum())} look-alikes)",
     "Results will keep changing as cases are added"),
    ("Note on accuracy", "Use AUC + sensitivity/specificity",
     "With 35 sarcoidosis vs 11 others, always answering 'sarcoidosis' would score 76% accuracy, so accuracy alone is misleading"),
    (None, None, None),
    ("Progress", "Round 1 (30 cases)", "Now"),
    ("AUC", 0.62, round(auc, 2)),
    ("Sensitivity", 0.42, "=B8"),
    ("Specificity", 0.55, "=B9"),
]
for r in rows:
    s.append(list(r))
s.column_dimensions["A"].width = 36
s.column_dimensions["B"].width = 26
s.column_dimensions["C"].width = 70
for row in s.iter_rows():
    for c in row:
        c.font = Font(name=F)
        c.alignment = Alignment(wrap_text=True, vertical="top")
HEAD = {"Main results", "Confusion matrix", "Why the numbers are limited", "Progress"}
for row in s.iter_rows():
    lab = row[0].value
    if lab == "Sarcoidosis model – test results":
        row[0].font = Font(name=F, bold=True, size=14)
    elif lab in HEAD:
        for c in row:
            c.font = Font(name=F, bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor=BLUE)
    elif lab in ("Accuracy", "Sensitivity (sarcoidosis caught)", "Specificity (look-alikes cleared)"):
        row[1].number_format = "0%"
    elif lab in ("Sensitivity", "Specificity"):
        row[1].number_format = "0%"
        row[2].number_format = "0%"
    elif lab and str(lab).startswith(("Average score", "Average findings")):
        row[1].number_format = "0.0"
s["B4"].number_format = "0%"
s["B4"].font = Font(name=F, color="0000FF")
xlsx = OUT / "Test_Results.xlsx"
wb.save(xlsx)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})
fig, ax = plt.subplots(figsize=(8, 3.4))
rng = np.random.default_rng(1)
for k, (lab, col) in enumerate((("Other", "#" + GREY), ("Sarcoidosis", "#" + BLUE))):
    v = res[res.Actual == lab].Score.values
    ax.scatter(v, k + rng.uniform(-0.15, 0.15, len(v)), s=70, color=col, edgecolor="#555", zorder=3)
    ax.plot([v.mean()] * 2, [k - 0.3, k + 0.3], color="#" + RED, lw=2)
    ax.text(v.mean(), k + 0.36, f"avg {v.mean():.1f}", color="#" + RED, ha="center", fontsize=10)
ax.set_yticks([0, 1], ["Look-alike\ndiseases", "Sarcoidosis"])
ax.set_ylim(-0.6, 1.7)
ax.set_xlabel("Model score (points)")
ax.set_title(f"Test on {n} cases: sarcoidosis scored higher on average (AUC {auc:.2f})",
             loc="left", fontweight="bold", fontsize=12)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(OUT / "5_test_scores.png", dpi=200)
print("saved", xlsx, "AUC", round(auc, 2))

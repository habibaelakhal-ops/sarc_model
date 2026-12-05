"""Builds the multi-disease results: outputs/Multi_Disease_Results.xlsx + charts.
Run:  python make_outputs_multi.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import roc_auc_score

import engine_multi as e

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
C = e.CLASSES
COL = {"Sarcoidosis": "#257de0", "Tuberculosis": "#f47230", "Lymphoma": "#00b894", "Other": "#f2a600"}
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK})
LABS = ["esr_high", "crp_high", "anemia", "ldh_high", "wbc_high"]

df = e.load()
table = e.fit(df)
loo = e.leave_one_out(df)
loo_nolab = e.leave_one_out(df, [f for f in e.FEATURES if f not in LABS])


def metrics(r):
    rows = []
    for c in C:
        y, p = r.Actual == c, r.Predicted == c
        rows.append({"Disease": c, "Cases": int(y.sum()),
                     "Sensitivity (found)": (y & p).sum() / y.sum(),
                     "Specificity (correctly ruled out)": (~y & ~p).sum() / (~y).sum(),
                     "AUC": roc_auc_score(y, r[f"P({c})"])})
    return pd.DataFrame(rows)


m_all, m_nolab = metrics(loo), metrics(loo_nolab)
acc, acc_nl = (loo.Actual == loo.Predicted).mean(), (loo_nolab.Actual == loo_nolab.Predicted).mean()
bal, bal_nl = m_all["Sensitivity (found)"].mean(), m_nolab["Sensitivity (found)"].mean()
cm = pd.crosstab(loo.Actual, loo.Predicted).reindex(index=C, columns=C, fill_value=0)

prof = []
for f in e.FEATURES:
    r = {"Finding": e.LABEL[f]}
    for c in C:
        t = table[f][c]
        r[f"{c} %"] = t["yes"] / t["n"] if t["n"] else None
        r[f"{c} (n recorded)"] = t["n"]
    prof.append(r)
prof = pd.DataFrame(prof)
pts = e.points(table)
priors = pd.DataFrame([{"Finding": e.LABEL[f], **{c: v[c] for c in C}} for f, v in e.CFG["expert_priors"].items()])

examples = {
    "Typical sarcoidosis\n(cough, breathlessness, abnormal X-ray,\nhigh ACE, skin lesions, TB test negative)":
        {"cough": 1, "dyspnea": 1, "cxr_abnormal": 1, "ace_high": 1, "skin": 1, "tb_test_pos": 0, "night_sweats": 0},
    "Typical TB\n(fever, night sweats, weight loss,\ncough, TB test positive)":
        {"fever_fatigue": 1, "night_sweats": 1, "weight_loss": 1, "cough": 1, "tb_test_pos": 1, "cxr_abnormal": 1},
    "Typical lymphoma\n(enlarged lymph nodes & spleen,\nnight sweats, weight loss, high LDH)":
        {"lymph_nodes": 1, "spleen": 1, "night_sweats": 1, "weight_loss": 1, "ldh_high": 1, "cough": 0},
}
ex_rows = []
for k, pat in examples.items():
    pr, _ = e.predict(table, pat)
    ex_rows.append({"Example": k.split("\n")[0], "Findings": " ".join(k.split("\n")[1:]), **{c: pr[c] for c in C}})
ex = pd.DataFrame(ex_rows)

summary = [
    ("Multi-disease model – results", ""),
    ("Diseases", "Sarcoidosis · Tuberculosis · Lymphoma · Other look-alikes"),
    ("Method", "Naive Bayes (yes/no findings) with expert starting values, equal starting chance for each disease"),
    ("Test", "Leave-one-out cross-validation: each case predicted by a model built without it"),
    ("Cases used", len(df)),
    ("  Sarcoidosis", int((df.Class == "Sarcoidosis").sum())),
    ("  Tuberculosis", int((df.Class == "Tuberculosis").sum())),
    ("  Lymphoma", int((df.Class == "Lymphoma").sum())),
    ("  Other look-alikes", int((df.Class == "Other").sum())),
    ("Left out", "4 repeats in the sarcoidosis file (cases 29, 30, 31, 50)"),
    ("", ""),
    ("Correct disease picked (accuracy)", acc),
    ("Balanced accuracy (average of the 4 sensitivities)", bal),
    ("Without lab findings", f"accuracy {acc_nl:.0%} · balanced {bal_nl:.0%}"),
    ("", ""),
    ("Data warnings", ""),
    ("1", "Each disease's cases come mostly from its own file, built differently. Part of what the model separates may be the file, not the disease. Results are likely optimistic."),
    ("2", "TB and lymphoma files record every symptom as 0/1 with nothing missing, and the lymphoma labs are complete and move together almost perfectly. Confirm these values were taken from the papers, not estimated."),
    ("3", "Some findings exist in only some files (e.g. cough is not recorded for lymphoma, ACE only for sarcoidosis). For those, the expert starting values do the work – see the 'Starting values' sheet."),
    ("4", "'Other' has only 11 mixed cases, so it is the weakest group."),
]

xlsx = OUT / "Multi_Disease_Results.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    pd.DataFrame(summary, columns=["Item", "Value"]).to_excel(w, sheet_name="Summary", index=False)
    m_all.to_excel(w, sheet_name="Results per disease", index=False)
    m_nolab.to_excel(w, sheet_name="Results per disease", index=False, startrow=len(m_all) + 4)
    cm.to_excel(w, sheet_name="Confusion matrix")
    prof.to_excel(w, sheet_name="Disease profiles", index=False)
    pts.to_excel(w, sheet_name="Points per disease", index=False)
    ex.to_excel(w, sheet_name="Example patients", index=False)
    loo.to_excel(w, sheet_name="Per-case predictions", index=False)
    priors.to_excel(w, sheet_name="Starting values", index=False)

wb = load_workbook(xlsx)
for ws in wb:
    for c in ws[1]:
        c.font = Font(name="Arial", bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="2E6DA4")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if not (c.font and c.font.bold):
                c.font = Font(name="Arial")
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for col in ws.columns:
        w_ = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(10, w_ + 2), 70)
s = wb["Summary"]
s.column_dimensions["A"].width = 46
s.column_dimensions["B"].width = 110
for row in s.iter_rows(min_row=2):
    if row[0].value in ("Correct disease picked (accuracy)", "Balanced accuracy (average of the 4 sensitivities)"):
        row[1].number_format = "0%"
    if row[0].value in ("Data warnings",):
        row[0].font = Font(name="Arial", bold=True)
r = wb["Results per disease"]
r.cell(len(m_all) + 4, 1, "Same test without lab findings (ESR, CRP, Hb, LDH, WBC)").font = Font(name="Arial", bold=True)
for row in r.iter_rows(min_row=2):
    for c in row[2:5]:
        if isinstance(c.value, float):
            c.number_format = "0%" if c.column < 5 else "0.00"
for name, first in (("Disease profiles", 2), ("Example patients", 3), ("Per-case predictions", 6)):
    ws = wb[name]
    for row in ws.iter_rows(min_row=2):
        for c in row[first - 1:]:
            if isinstance(c.value, float) and c.value <= 1:
                c.number_format = "0%"
wr = wb["Starting values"]
wr.cell(1, 7, "Rough clinical estimates (share of patients with the finding). Please have a doctor review.").font = Font(name="Arial", italic=True)
for row in wr.iter_rows(min_row=2):
    for c in row[1:5]:
        c.number_format = "0%"
wb.save(xlsx)

# 1. Disease profiles heatmap
mat = np.array([[np.nan if r[f"{c} (n recorded)"] < 5 else r[f"{c} %"] for c in C] for _, r in prof.iterrows()], dtype=float)
fig, ax = plt.subplots(figsize=(9, 11))
ax.imshow(np.nan_to_num(mat, nan=-1), cmap=matplotlib.colors.ListedColormap(["#f3f4f6"] + [plt.get_cmap("Blues")(x) for x in np.linspace(0.08, 0.95, 100)]),
          vmin=-0.01, vmax=1, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, "–" if np.isnan(v) else f"{v:.0%}", ha="center", va="center", fontsize=11,
                color=MUTED if np.isnan(v) else ("white" if v > 0.55 else INK))
ax.set_xticks(range(len(C)), C, fontsize=12, color=INK)
ax.xaxis.tick_top()
ax.set_yticks(range(len(prof)), prof.Finding, fontsize=11, color=INK)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-.5, len(C)), minor=True)
ax.set_yticks(np.arange(-.5, len(prof)), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="both", length=0)
ax.set_title("How often each finding appears in each disease", loc="left", fontweight="bold", fontsize=14, pad=36)
fig.text(0.01, 0.01, "– = fewer than 5 cases recorded for that disease", color=MUTED, fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "1_disease_profiles.png", dpi=200)
plt.close(fig)

# 2. Confusion matrix
fig, ax = plt.subplots(figsize=(8, 6.5))
cmn = cm.values / cm.values.sum(axis=1, keepdims=True)
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm.values[i, j]}", ha="center", va="center", fontsize=16, fontweight="bold",
                color="white" if cmn[i, j] > 0.55 else INK)
ax.set_xticks(range(4), C)
ax.set_yticks(range(4), [f"{c}\n({cm.values[i].sum()} cases)" for i, c in enumerate(C)])
ax.set_xlabel("Model's answer", fontsize=12)
ax.set_ylabel("Real diagnosis", fontsize=12)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-.5, 4), minor=True)
ax.set_yticks(np.arange(-.5, 4), minor=True)
ax.grid(which="minor", color="white", linewidth=3)
ax.tick_params(which="both", length=0)
ax.set_title(f"What the model answered vs the real diagnosis  ·  {acc:.0%} correct", loc="left", fontweight="bold", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "2_confusion_matrix.png", dpi=200)
plt.close(fig)

# 3. Results per disease (small multiples, one measure per panel)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
for ax, (col, title, fmt) in zip(axs, [("Sensitivity (found)", "Found (sensitivity)", "{:.0%}"),
                                       ("Specificity (correctly ruled out)", "Correctly ruled out (specificity)", "{:.0%}"),
                                       ("AUC", "Ranking ability (AUC)", "{:.2f}")]):
    vals = m_all[col].values
    ax.barh(range(4), vals, color=[COL[c] for c in C], height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.02, i, fmt.format(v), va="center", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, .5, 1], ["0", ".5", "1"] if col == "AUC" else ["0%", "50%", "100%"])
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
axs[0].set_yticks(range(4), C, fontsize=12, color=INK)
axs[0].invert_yaxis()
fig.suptitle("Results per disease (leave-one-out test)", x=0.01, ha="left", fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "3_results_per_disease.png", dpi=200)
plt.close(fig)

# 4. Top findings per disease
fig, axs = plt.subplots(2, 2, figsize=(13, 9))
for ax, c in zip(axs.flat, C):
    t = pts[["Finding", c]][pts[c] > 0].sort_values(c, ascending=False).head(6).iloc[::-1]
    ax.barh(t.Finding, t[c], color=COL[c], height=0.6)
    for i, v in enumerate(t[c]):
        ax.text(v + 0.1, i, f"{v:+g}", va="center", fontsize=12, fontweight="bold")
    ax.set_title(c, loc="left", fontweight="bold", fontsize=13)
    ax.set_xlim(0, max(pts[C].max()) + 1.2)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=13)
fig.suptitle("Strongest clues for each disease (points: +2 = twice as common as in the other diseases)",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "4_top_findings_per_disease.png", dpi=200)
plt.close(fig)

# 5. Example predictions
fig, axs = plt.subplots(len(ex), 1, figsize=(11, 7.5))
for ax, (_, r) in zip(axs, ex.iterrows()):
    vals = [r[c] for c in C]
    ax.barh(range(4), vals, color=[COL[c] for c in C], height=0.62, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks(range(4), C, fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"{r['Example']}  —  {r['Findings']}", loc="left", fontsize=11.5, fontweight="bold")
fig.suptitle("Example patients: the model's % for each disease", x=0.01, ha="left", fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "5_example_predictions.png", dpi=200)
plt.close(fig)

# 6. Cases per disease
fig, ax = plt.subplots(figsize=(8, 4.2))
cnt = [int((df.Class == c).sum()) for c in C]
ax.bar(C, cnt, color=[COL[c] for c in C], width=0.6)
for i, v in enumerate(cnt):
    ax.text(i, v + 1, str(v), ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("Cases")
ax.set_ylim(0, max(cnt) * 1.2)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.tick_params(axis="x", labelcolor=INK, labelsize=12)
ax.set_title(f"Cases used: {len(df)} published case reports", loc="left", fontweight="bold", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "6_cases_per_disease.png", dpi=200)
plt.close(fig)

print("accuracy", round(acc, 3), "balanced", round(bal, 3))
print(m_all.round(2).to_string())
print(ex.round(2).to_string())

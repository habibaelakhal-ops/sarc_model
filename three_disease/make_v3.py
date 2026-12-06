import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from pathlib import Path
import engine_v3 as e

HERE = Path(__file__).parent
OUT = HERE / 'outputs'
OUT.mkdir(exist_ok=True)
C = e.CLASSES
COL = {'Sarcoidosis': '#257de0', 'Tuberculosis': '#f47230', 'Lymphoma': '#00b894'}
cfg = e.CFG
df = e.load()
y = np.array([C.index(c) for c in df.Class])
table = e.fit(df)

LABEL = {s['id']: s['label'] for s in cfg['symptoms']}
LABEL.update({f"lab:{l['id']}": f"{l['label']} {'high' if l['abnormal'] == 'high' else 'low'}" for l in cfg['labs']})
for inv in cfg['investigations']:
    for o in inv['options']:
        LABEL[f"{inv['id']}:{o['id']}"] = f"{inv['label'].split(' (')[0]}: {o['label'].split(' (')[0]}"


def is_test(k):
    return ':' in k and not k.startswith('lab:')


def metrics(P):
    pred = P.argmax(1)
    per = {}
    for i, c in enumerate(C):
        tp = int(((pred == i) & (y == i)).sum()); fn = int(((pred != i) & (y == i)).sum())
        tn = int(((pred != i) & (y != i)).sum()); fp = int(((pred == i) & (y != i)).sum())
        per[c] = {'cases': int((y == i).sum()), 'sensitivity': round(tp / (tp + fn), 4), 'specificity': round(tn / (tn + fp), 4),
                  'auc': round(float(roc_auc_score(y == i, P[:, i])), 4)}
    conf = [[int(((y == i) & (pred == j)).sum()) for j in range(3)] for i in range(3)]
    return {'accuracy': round(float((pred == y).mean()), 4),
            'balanced_accuracy': round(float(np.mean([per[c]['sensitivity'] for c in C])), 4),
            'per_disease': per, 'confusion': conf}, pred


P_all = e.leave_one_out(df)
P_nt = e.leave_one_out(df, lambda k: not is_test(k))
P_sym = e.leave_one_out(df, lambda k: ':' not in k)
R, pred = metrics(P_all)
R_nt, _ = metrics(P_nt)
R_sym, _ = metrics(P_sym)
print('all', R['accuracy'], R['per_disease'])
print('no tests', R_nt['accuracy'], 'symptoms only', R_sym['accuracy'])

# ---------- JSON for the website ----------
model = {
    'version': '3.0',
    'classes': C,
    'colors': COL,
    'method': 'Points per finding = log2(how often the finding is seen in this disease / average of the three). '
              'Totals become percentages that add to 100. Normal or negative test results give 0 points. '
              'Lab points are scaled by how far the value is outside the normal range (1/3, 2/3, full).',
    'symptoms': [{**{k: s[k] for k in ('id', 'label', 'group')}, 'points': table[s['id']]['points'],
                  'cases_recorded': table[s['id']]['n']} for s in cfg['symptoms']],
    'labs': [{**{k: l[k] for k in ('id', 'label', 'unit', 'low', 'high', 'abnormal')}, 'points': table[f"lab:{l['id']}"]['points'],
              'cases_recorded': table[f"lab:{l['id']}"]['n']} for l in cfg['labs']],
    'investigations': [{'id': inv['id'], 'label': inv['label'],
                        'options': [{'id': o['id'], 'label': o['label'], 'neutral': o['neutral'],
                                     'points': table[f"{inv['id']}:{o['id']}"]['points']} for o in inv['options']]}
                       for inv in cfg['investigations']],
    'lab_severity': {'high': [1.5, 2.0], 'low': [1.15, 1.35], 'weights': [1 / 3, 2 / 3, 1]},
    'results': {**R, 'without_tests_accuracy': R_nt['accuracy'], 'symptoms_only_accuracy': R_sym['accuracy'],
                'without_tests': R_nt['per_disease'], 'cases': int(len(df)),
                'cases_per_disease': {c: int((y == i).sum()) for i, c in enumerate(C)}},
    'test_vectors': [],
    'warnings': [
        'The scan, biopsy, eye and heart test results have no case data yet: their points come from clinical estimates only.',
        'Each disease comes mostly from its own file, so differences in how the files were filled in can make the test look better than real use.',
        'The lymphoma file looks generated (no missing values, itching in 92% of cases) - please check with real cases.',
        'For students and research only. Not for diagnosing patients.'],
}
for i in [0, 20, 40, 60, 100, 130]:
    r = df.iloc[i].to_dict()
    f = e.patient_from_row(r)
    pr, _, _ = e.score(table, f)
    model['test_vectors'].append({
        'case': r['Case ID'],
        'symptoms': [s['id'] for s in cfg['symptoms'] if r.get(s['id']) == 1],
        'labs': {l['id']: float(r[f"lab_{l['id']}"]) for l in cfg['labs'] if not pd.isna(r.get(f"lab_{l['id']}"))},
        'tests': {inv['id']: r[f"inv_{inv['id']}"] for inv in cfg['investigations'] if isinstance(r.get(f"inv_{inv['id']}"), str)},
        'expected': [round(float(x), 6) for x in pr]})
json.dump(model, open(OUT / 'model_v3.json', 'w'), indent=1)

# ---------- Excel ----------
with pd.ExcelWriter(OUT / 'Three_Disease_Results.xlsx') as w:
    pd.DataFrame([
        ['Cases used', len(df)], *[[f'{c} cases', int((y == i).sum())] for i, c in enumerate(C)],
        ['Test method', 'Leave-one-out (each case tested by a model that never saw it)'],
        ['Accuracy (all findings)', f"{R['accuracy']:.0%}"], ['Balanced accuracy', f"{R['balanced_accuracy']:.0%}"],
        ['Accuracy without tests/scans (symptoms + labs)', f"{R_nt['accuracy']:.0%}"],
        ['Accuracy with symptoms only', f"{R_sym['accuracy']:.0%}"]], columns=['Item', 'Value']).to_excel(w, sheet_name='Summary', index=False)
    pd.DataFrame([{'Disease': c, 'Cases': v['cases'], 'Sensitivity': f"{v['sensitivity']:.0%}", 'Specificity': f"{v['specificity']:.0%}",
                   'AUC': round(v['auc'], 2)} for c, v in R['per_disease'].items()]).to_excel(w, sheet_name='Results per disease', index=False)
    pd.DataFrame(R['confusion'], index=[f'True {c}' for c in C], columns=[f'Predicted {c}' for c in C]).to_excel(w, sheet_name='Confusion matrix')
    rows = []
    for k, v in table.items():
        rows.append({'Finding': LABEL[k], 'Type': 'Test result' if is_test(k) else ('Lab' if k.startswith('lab:') else 'Symptom'),
                     **{f'{c} points': v['points'][i] for i, c in enumerate(C)},
                     **{f'{c} cases recorded': v['n'][i] for i, c in enumerate(C)}})
    pd.DataFrame(rows).to_excel(w, sheet_name='Points per finding', index=False)
    pp = df[['Case ID', 'Source', 'Diagnosis', 'Class']].copy()
    for i, c in enumerate(C):
        pp[f'{c} %'] = (P_all[:, i] * 100).round(1)
    pp['Predicted'] = [C[j] for j in pred]
    pp['Correct'] = np.where(pp.Predicted == pp.Class, 'Yes', 'No')
    pp.to_excel(w, sheet_name='Per-case predictions', index=False)
    df.to_excel(w, sheet_name='Cases used', index=False)

# ---------- Charts ----------
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(3)
for j, (m, lab) in enumerate([('sensitivity', 'Sensitivity'), ('specificity', 'Specificity')]):
    vals = [R['per_disease'][c][m] * 100 for c in C]
    bars = ax.bar(x + (j - .5) * .36, vals, .34, color=[COL[c] for c in C], alpha=1 if j == 0 else .55, label=lab)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f'{v:.0f}%', ha='center', fontsize=10)
ax.set_xticks(x, C); ax.set_ylim(0, 110); ax.set_ylabel('%')
ax.set_title(f"Test results per disease (leave-one-out, {len(df)} cases)\nDark = sensitivity, light = specificity")
fig.tight_layout(); fig.savefig(OUT / 'chart1_results_per_disease.png', dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5))
cm = np.array(R['confusion'])
ax.imshow(cm, cmap='Blues')
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=14)
ax.set_xticks(range(3), C); ax.set_yticks(range(3), C)
ax.set_xlabel('Model said'); ax.set_ylabel('Real diagnosis'); ax.set_title(f"Confusion matrix - accuracy {R['accuracy']:.0%}")
fig.tight_layout(); fig.savefig(OUT / 'chart2_confusion_matrix.png', dpi=180); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
for i, c in enumerate(C):
    top = sorted(table.items(), key=lambda kv: -kv[1]['points'][i])[:10][::-1]
    axes[i].barh([LABEL[k][:38] for k, _ in top], [v['points'][i] for _, v in top], color=COL[c])
    axes[i].set_title(c, color=COL[c], fontweight='bold'); axes[i].set_xlabel('Points')
fig.suptitle('Top 10 findings that add the most points to each disease'); fig.tight_layout(); fig.savefig(OUT / 'chart3_top_findings.png', dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
labels = ['Symptoms only', 'Symptoms + labs', 'Symptoms + labs + tests']
vals = [R_sym['accuracy'] * 100, R_nt['accuracy'] * 100, R['accuracy'] * 100]
bars = ax.bar(labels, vals, color=['#9bbbe6', '#5b9be0', '#257de0'])
for b_, v in zip(bars, vals):
    ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f'{v:.0f}%', ha='center')
ax.set_ylim(0, 105); ax.set_ylabel('Accuracy %'); ax.set_title('Accuracy as more information is entered')
fig.tight_layout(); fig.savefig(OUT / 'chart4_accuracy_by_inputs.png', dpi=180); plt.close(fig)
print('done')

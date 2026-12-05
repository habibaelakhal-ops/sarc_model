import sys
import numpy as np
import pandas as pd

from pathlib import Path
IN = str(Path(__file__).parent / 'data' / 'raw') + '/'
OUT = str(Path(__file__).parent / 'data' / 'combined_cases.xlsx')


def num(v):
    v = pd.to_numeric(v, errors='coerce')
    return np.nan if pd.isna(v) or v == 99 else float(v)


def b(*vals):
    vs = [num(v) for v in vals]
    if any(v == 1 for v in vs):
        return 1
    if any(v == 0 for v in vs):
        return 0
    return np.nan


def hi(v, t):
    v = num(v)
    return np.nan if pd.isna(v) else int(v > t)


def lo(v, t):
    v = num(v)
    return np.nan if pd.isna(v) else int(v < t)


rows = []
tb = pd.read_excel(IN + 'TB_data_set.xlsx', header=1)
for _, r in tb.iterrows():
    is_tb = r.iloc[-1] == 1
    rows.append(dict(Source='TB file', **{'Original case': r['Case No.']}, Gender=r['Gender'], Age=num(r['Age (Yrs)']),
                     **{'Final diagnosis': str(r['TB Type ']).strip()}, Class='Tuberculosis' if is_tb else 'Other',
                     fever_fatigue=b(r['Fever'], r['Fatigue']), night_sweats=b(r['Night Sweats']), weight_loss=b(r['Weight Loss']),
                     anorexia_nausea=b(r['Anorexia/Nausea']), dyspnea=b(r['Dyspnea']), cough=b(r['Cough']),
                     abdominal=b(r['GI(Gastrointestinal ) Symptoms']), joint_bone=b(r['Bone/Joint Pain']), skin=b(r['Skin Lesions']),
                     neuro=b(r['Neuro Symptoms']), cxr_abnormal=b(r['Chest X-Ray']), tb_test_pos=b(r['TST / QuantiFERON']),
                     esr_high=hi(r['ESR (mm/h)'], 20), crp_high=hi(r['CRP (mg/L)'], 10), anemia=lo(r['Hb (g/dL)'], 12),
                     wbc_high=hi(r['WBC (x10^9/L)'], 11)))

ly = pd.read_excel(IN + 'lymphoma_database.xlsx', sheet_name=0, header=1)
for _, r in ly.iterrows():
    dx = str(r['Final Lymphoma Diagnosis']).strip()
    other = r['Lymphoma Category'] == 'Hodgkin Mimic'
    rows.append(dict(Source='Lymphoma file', **{'Original case': f"Case {int(r['Case No.'])}"}, Gender=r['Gender'], Age=num(r['Age (years)']),
                     **{'Final diagnosis': dx}, Class='Other' if other else 'Lymphoma',
                     fever_fatigue=b(r['Fever (>38°C)'], r['Fatigue']), night_sweats=b(r['Night Sweats']),
                     weight_loss=b(r['Weight Loss (>10%)']), dyspnea=b(r['Dyspnea / Chest Pain']),
                     lymph_nodes=b(r['Painless Lymphadenopathy']), spleen=b(r['Splenomegaly']), liver=b(r['Hepatomegaly']),
                     abdominal=b(r['Abdominal Pain']), esr_high=hi(r['ESR (mm/h)'], 20), crp_high=hi(r['CRP (mg/L)'], 10),
                     anemia=lo(r['Hb (g/dL)'], 12), wbc_high=hi(r['WBC (x10^9/L)'], 11), ldh_high=hi(r['LDH (U/L)'], 250)))

sa = pd.read_excel(IN + 'Sarcoidosis.xlsx', sheet_name=0, header=1)
DUP = {29: 'Repeat of case 1', 30: 'Repeat of case 5', 31: 'Repeat of case 6', 50: 'Repeat of case 2'}
for _, r in sa.iterrows():
    n = int(str(r['Case No.']).split()[-1])
    name = str(r['Disease Name']).strip()
    low = name.lower()
    if r.iloc[60] == 1:
        cls = 'Sarcoidosis'
    elif 'tubercul' in low:
        cls = 'Tuberculosis'
    elif 'lymphoma' in low:
        cls = 'Lymphoma'
    else:
        cls = 'Other'
    ace_q, ace_n = num(r.iloc[47]), num(r.iloc[49])
    ace = 1 if (ace_q == 1 or (not pd.isna(ace_n) and ace_n > 52)) else (0 if (ace_q == 0 or not pd.isna(ace_n)) else np.nan)
    wbc = num(r.iloc[52])
    if not pd.isna(wbc) and wbc > 200:
        wbc = wbc / 1000
    rows.append(dict(Source='Sarcoidosis file', **{'Original case': f'Case {n}'}, Gender=r['Gender'], Age=num(r['Age (Yrs)']),
                     **{'Final diagnosis': name}, Class=cls,
                     fever_fatigue=b(r.iloc[7]), night_sweats=b(r.iloc[6]), weight_loss=b(r.iloc[11]), anorexia_nausea=b(r.iloc[10]),
                     dyspnea=b(r.iloc[20]), cough=b(r.iloc[17]), lymph_nodes=b(r.iloc[15]), spleen=b(r.iloc[12]), liver=b(r.iloc[13]),
                     abdominal=b(r.iloc[8], r.iloc[9]), joint_bone=b(r.iloc[5]), skin=b(r.iloc[23]), neuro=b(r.iloc[19]),
                     cxr_abnormal=b(r.iloc[25]), tb_test_pos=b(r.iloc[32], r.iloc[33]), ace_high=ace,
                     esr_high=hi(r.iloc[53], 20), crp_high=hi(r.iloc[50], 10), anemia=lo(r.iloc[54], 12),
                     wbc_high=np.nan if pd.isna(wbc) else int(wbc > 11), ldh_high=hi(r.iloc[51], 250),
                     **{'Use in model': 'No' if n in DUP else 'Yes', 'Note': DUP.get(n, '')}))

df = pd.DataFrame(rows)
df['Use in model'] = df['Use in model'].fillna('Yes')
df['Note'] = df['Note'].fillna('')
df.loc[(df.Source == 'Lymphoma file') & (df.Class == 'Other'), 'Note'] = 'Mimic of lymphoma (EBV mononucleosis) – counted as Other'
df.loc[(df.Source == 'TB file') & (df.Class == 'Other'), 'Note'] = 'Not TB – counted as Other'
abbr = {'TB file': 'TB', 'Lymphoma file': 'LY', 'Sarcoidosis file': 'SA'}
df.insert(0, 'Case ID', [f"{abbr[s]}-{str(o).split()[-1]}" for s, o in zip(df.Source, df['Original case'])])
feat = ['fever_fatigue', 'night_sweats', 'weight_loss', 'anorexia_nausea', 'dyspnea', 'cough', 'lymph_nodes', 'spleen', 'liver',
        'abdominal', 'joint_bone', 'skin', 'neuro', 'cxr_abnormal', 'tb_test_pos', 'ace_high', 'esr_high', 'crp_high', 'anemia',
        'ldh_high', 'wbc_high']
df = df[['Case ID', 'Source', 'Original case', 'Gender', 'Age', 'Final diagnosis', 'Class', 'Use in model', 'Note'] + feat]
df.to_excel(OUT, sheet_name='Combined cases', index=False)
u = df[df['Use in model'] == 'Yes']
print(u.Class.value_counts().to_dict(), len(u))
print(u.groupby('Class')[feat].apply(lambda x: x.notna().sum()).T.to_string())

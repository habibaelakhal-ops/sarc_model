import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / 'raw'
OUT = HERE / 'data' / 'cases_v3.xlsx'

LAB_COLS = ['ace', 'calcium', 'crp', 'esr', 'hemoglobin', 'wbc', 'lymphocytes', 'platelets', 'ldh', 'b2m', 'alp', 'ast', 'alt', 'bilirubin']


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


rows = []
tb = pd.read_excel(RAW / 'TB_data_set.xlsx', header=1)
for _, r in tb.iterrows():
    if r.iloc[-1] != 1:
        continue
    wbc = num(r['WBC (x10^9/L)'])
    rows.append({'Case ID': f"TB-{str(r['Case No.']).split()[-1]}", 'Source': 'TB file', 'Diagnosis': str(r['TB Type ']).strip(),
                 'Class': 'Tuberculosis',
                 'fever': b(r['Fever']), 'fatigue': b(r['Fatigue']), 'night_sweats': b(r['Night Sweats']), 'weight_loss': b(r['Weight Loss']),
                 'anorexia_nausea': b(r['Anorexia/Nausea']), 'cough': b(r['Cough']), 'dyspnea': b(r['Dyspnea']),
                 'chest_pain': b(r['Chest Pain']), 'hemoptysis': b(r['Hemoptysis']), 'neuro': b(r['Neuro Symptoms']),
                 'abdominal_pain': b(r['GI(Gastrointestinal ) Symptoms']), 'urinary': b(r['GU(Genitourinary ) Symptoms']),
                 'joint_bone': b(r['Bone/Joint Pain']), 'skin': b(r['Skin Lesions']),
                 'inv_tb_test': {1: 'positive', 0: 'negative'}.get(b(r['TST / QuantiFERON'])),
                 'inv_sputum': {1: 'positive', 0: 'negative'}.get(b(r['Sputum AFB'], r['GeneXpert / PCR'], r['M. TB Culture'])),
                 'lab_hemoglobin': num(r['Hb (g/dL)']), 'lab_esr': num(r['ESR (mm/h)']), 'lab_crp': num(r['CRP (mg/L)']), 'lab_wbc': wbc})

ly = pd.read_excel(RAW / 'lymphoma_database.xlsx', sheet_name=0, header=1)
for _, r in ly.iterrows():
    if r['Lymphoma Category'] == 'Hodgkin Mimic':
        continue
    rows.append({'Case ID': f"LY-{int(r['Case No.'])}", 'Source': 'Lymphoma file', 'Diagnosis': str(r['Final Lymphoma Diagnosis']).strip(),
                 'Class': 'Lymphoma',
                 'fever': b(r['Fever (>38°C)']), 'fatigue': b(r['Fatigue']), 'night_sweats': b(r['Night Sweats']),
                 'weight_loss': b(r['Weight Loss (>10%)']), 'lymph_nodes': b(r['Painless Lymphadenopathy']), 'spleen': b(r['Splenomegaly']),
                 'liver': b(r['Hepatomegaly']), 'itching': b(r[' Pruritus']), 'abdominal_pain': b(r['Abdominal Pain']),
                 'dyspnea': b(r['Dyspnea / Chest Pain']), 'mass': b(r.iloc[14]),
                 'lab_ldh': num(r['LDH (U/L)']), 'lab_esr': num(r['ESR (mm/h)']), 'lab_hemoglobin': num(r['Hb (g/dL)']),
                 'lab_wbc': num(r['WBC (x10^9/L)']), 'lab_platelets': num(r['Platelets (x10^9/L)']),
                 'lab_b2m': num(r['Beta-2 Microglobulin (mg/L)']), 'lab_crp': num(r['CRP (mg/L)'])})

sa = pd.read_excel(RAW / 'Sarcoidosis.xlsx', sheet_name=0, header=1)
DUP = {29, 30, 31, 50}
for _, r in sa.iterrows():
    n = int(str(r['Case No.']).split()[-1])
    if n in DUP:
        continue
    name = str(r['Disease Name']).strip()
    low = name.lower()
    if r.iloc[60] == 1:
        cls = 'Sarcoidosis'
    elif 'tubercul' in low:
        cls = 'Tuberculosis'
    elif 'lymphoma' in low:
        cls = 'Lymphoma'
    else:
        continue
    ace_q, ace = num(r.iloc[47]), num(r.iloc[49])
    if pd.isna(ace) and ace_q == 1:
        ace = 80.0
    elif pd.isna(ace) and ace_q == 0:
        ace = 30.0
    wbc = num(r.iloc[52])
    if not pd.isna(wbc) and wbc > 200:
        wbc = wbc / 1000
    balf = num(r.iloc[59])
    rows.append({'Case ID': f'SA-{n}', 'Source': 'Sarcoidosis file', 'Diagnosis': name, 'Class': cls,
                 'joint_bone': b(r.iloc[5]), 'night_sweats': b(r.iloc[6]), 'fatigue': b(r.iloc[7]), 'abdominal_pain': b(r.iloc[8]),
                 'diarrhea': b(r.iloc[9]), 'anorexia_nausea': b(r.iloc[10]), 'weight_loss': b(r.iloc[11]), 'spleen': b(r.iloc[12]),
                 'liver': b(r.iloc[13]), 'jaundice': b(r.iloc[14]), 'lymph_nodes': b(r.iloc[15]), 'nose': b(r.iloc[16]),
                 'cough': b(r.iloc[17]), 'mouth_ulcers': b(r.iloc[18]), 'neuro': b(r.iloc[19]), 'dyspnea': b(r.iloc[20]),
                 'muscle_pain': b(r.iloc[21]), 'palpitations': b(r.iloc[22]), 'skin': b(r.iloc[23]),
                 'inv_tb_test': {1: 'positive', 0: 'negative'}.get(b(r.iloc[32], r.iloc[33])),
                 'inv_sputum': {1: 'positive', 0: 'negative'}.get(b(r.iloc[34])),
                 'inv_balf': None if pd.isna(balf) else ('high' if balf > 3.5 else 'normal'),
                 'lab_ace': ace, 'lab_crp': num(r.iloc[50]), 'lab_ldh': num(r.iloc[51]), 'lab_wbc': wbc, 'lab_esr': num(r.iloc[53]),
                 'lab_hemoglobin': num(r.iloc[54]), 'lab_alp': num(r.iloc[55]), 'lab_ast': num(r.iloc[56]), 'lab_alt': num(r.iloc[57]),
                 'lab_bilirubin': num(r.iloc[58])})

if __name__ == '__main__':
    import json
    cfg = json.load(open(HERE / 'config_v3.json'))
    cols = ['Case ID', 'Source', 'Diagnosis', 'Class'] + [s['id'] for s in cfg['symptoms']] + \
           [f"lab_{l['id']}" for l in cfg['labs']] + [f"inv_{i['id']}" for i in cfg['investigations']]
    df = pd.DataFrame(rows).reindex(columns=cols)
    OUT.parent.mkdir(exist_ok=True)
    df.to_excel(OUT, sheet_name='Cases', index=False)
    print(df.Class.value_counts().to_dict(), len(df))
    print(df.groupby('Class').apply(lambda x: x.notna().sum()).T.iloc[4:].to_string())

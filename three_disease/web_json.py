"""Turns outputs/model_v3.json into the website's src/data/model_multi.json."""
import json, sys
import engine_v3 as e
m = json.load(open('outputs/model_v3.json'))
df = e.load(); t = e.fit(df); C = m['classes']
feats = []
def add(key, fid, label, group, kind):
    v = t[key]
    feats.append({'id': fid, 'label': label, 'group': group, 'kind': kind,
                  'points': dict(zip(C, v['points'])), 'recorded': dict(zip(C, v['n'])),
                  'present_pct': {c: (round(v['yes'][i] / v['n'][i], 3) if v['n'][i] else None) for i, c in enumerate(C)}})
for s in m['symptoms']: add(s['id'], s['id'], s['label'], s['group'], 'symptom')
for l in m['labs']: add(f"lab:{l['id']}", f"lab:{l['id']}", f"{l['label']} {'high' if l['abnormal']=='high' else 'low'}", 'Labs', 'lab')
for inv in m['investigations']:
    for o in inv['options']:
        if not o['neutral']:
            add(f"{inv['id']}:{o['id']}", f"{inv['id']}:{o['id']}", f"{inv['label'].split(' (')[0]}: {o['label']}", 'Tests & scans', 'test')
R = m['results']
web = {
  'version': m['version'], 'classes': C, 'colors': m['colors'], 'method': m['method'],
  'symptoms': [{k: s[k] for k in ('id','label','group','points')} for s in m['symptoms']],
  'labs': [{k: l[k] for k in ('id','label','unit','low','high','abnormal','points')} for l in m['labs']],
  'investigations': m['investigations'], 'lab_severity': m['lab_severity'],
  'features': feats,
  'results': {'cases': R['cases'], 'accuracy': R['accuracy'], 'balanced_accuracy': R['balanced_accuracy'],
              'without_tests_accuracy': R['without_tests_accuracy'], 'symptoms_only_accuracy': R['symptoms_only_accuracy'],
              'per_disease': [{'disease': c, **R['per_disease'][c]} for c in C],
              'confusion': {'rows_actual': C, 'cols_predicted': C, 'matrix': R['confusion']}},
  'test_vectors': m['test_vectors'], 'warnings': m['warnings'],
  'disclaimer': 'Research prototype for students. It ranks three possible diseases; it does not diagnose.',
}
json.dump(web, open(sys.argv[1], 'w'), indent=1)
print(len(feats), 'features')

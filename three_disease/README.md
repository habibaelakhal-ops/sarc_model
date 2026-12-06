# Three-disease score (Sarcoidosis / Tuberculosis / Lymphoma)

Percentages for the three diseases that add up to 100. Every symptom, abnormal lab and test/scan
result adds points to each disease (+1 point doubles the odds). Normal labs and normal/negative test
results add 0. Lab points are scaled by how abnormal the value is (1/3, 2/3, full).

Run from this folder:

    python build_v3.py      # raw sheets -> data/cases_v3.xlsx (135 cases)
    python make_v3.py       # leave-one-out test, outputs/Three_Disease_Results.xlsx, charts, model_v3.json
    python web_json.py ../path/to/sarcoscore/src/data/model_multi.json   # website model file

`config_v3.json` holds every finding, the normal ranges and the starting estimates per disease.
Scan, biopsy, eye and heart results have no case data yet, so their points come from those estimates.

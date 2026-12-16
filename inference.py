"""Triage inference for ANY supported dataset.

  python inference.py                                  # built-in demo patient (with SHAP explanation)
  python inference.py --input data.csv                 # score a CSV (any supported schema)
  python inference.py --input data.csv --label-col "Risk Category"   # also validate EWS/escalation vs a label
  python inference.py --input data.csv --max-rows 20000 --output preds.csv
"""
import argparse, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from triage_utils import (CLASSES, SEV_CLASSES, PLAN_CLASSES, FEATS, make_features, standardize,
                          news2_like, escalate, load_models, triage_dataframe,
                          find_label_column, evaluate_against_label)


def explain_row(models, x_row: pd.DataFrame, top_k=3):
    """Single-patient JSON in the hackathon output format, with SHAP top factors."""
    x = x_row[FEATS]
    p = models["final_diag"].predict_proba(x)[0]
    ps = models["final_sev"].predict_proba(x)[0]
    pp = models["final_plan"].predict_proba(x)[0]
    ews = news2_like(x_row.iloc[0])
    k = int(p.argmax()); dx = CLASSES[k]
    shp = models["explainer"].shap_values(x)
    shp = np.array(shp)[k][0] if isinstance(shp, list) else shp[0, :, k]
    expl = []
    for i in np.argsort(-np.abs(shp))[:top_k]:
        v = x.iloc[0, i]
        expl.append(f"{FEATS[i]} = {v:g} ({'raises' if shp[i] > 0 else 'lowers'} likelihood of {dx})")
    sev_i = SEV_CLASSES.index("Severe")
    unreliable = int(x_row["n_missing_core"].iloc[0]) >= 2
    return {"prediction": {
                "diagnosis": dx,
                "probabilities": {c: round(float(q), 3) for c, q in zip(CLASSES, p)},
                "severity": SEV_CLASSES[int(ps.argmax())],
                "care_pathway": PLAN_CLASSES[int(pp.argmax())],
                "escalate_to_clinician": bool(escalate(p[None], np.array([ps[sev_i]]), np.array([ews]))[0] or unreliable)},
            "early_warning_score": int(ews),
            "explanation": expl,
            "disclaimer": "Decision-support only. Not a medical diagnosis."}


DEMO = {"Age": 74, "Gender": "Male", "Symptom_1": "Fatigue", "Symptom_2": "Sore throat",
        "Symptom_3": "Fever", "Heart_Rate_bpm": 69, "Body_Temperature_C": 39.4,
        "Blood_Pressure_mmHg": "132/91", "Oxygen_Saturation_%": 94}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="CSV to score (any supported schema)")
    ap.add_argument("--output", default="predictions.csv")
    ap.add_argument("--label-col", default=None, help="optional ground-truth column, e.g. 'Risk Category'")
    ap.add_argument("--max-rows", type=int, default=None, help="random sample for very large files")
    ap.add_argument("--models-dir", default=".")
    ap.add_argument("--ews-threshold", type=int, default=5, help="escalate when early-warning score >= this")
    ap.add_argument("--json-first", type=int, default=2, help="print SHAP JSON for the first N rows")
    a = ap.parse_args()
    models = load_models(a.models_dir)

    if not a.input:
        raw = pd.DataFrame([DEMO]); a.json_first = 1
    else:
        raw = pd.read_csv(a.input)
        print(f"Loaded {a.input}: {raw.shape}")
        if a.max_rows and len(raw) > a.max_rows:
            raw = raw.sample(a.max_rows, random_state=42).reset_index(drop=True)
            print(f"Sampled {a.max_rows} rows")

    label_col = a.label_col or find_label_column(raw)
    out, X, rep = triage_dataframe(raw, models, t_ews=a.ews_threshold)

    if a.input:
        out.to_csv(a.output, index=False)
        print(f"\nSaved {len(out)} predictions -> {a.output}")
        print(f"Escalated to clinician: {out.escalate_to_clinician.mean():.1%}")
        print("EWS distribution:", out.EWS.value_counts().sort_index().to_dict())
        if label_col is not None and label_col in raw.columns:
            res, table = evaluate_against_label(out, raw.loc[raw.index.isin(out.index), label_col].reset_index(drop=True))
            print(f"\nValidation vs '{label_col}' (positive = '{res['positive_label']}'):")
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()})
            print(table.to_string(index=False))
            print("\nNote: if the file has no symptoms, only EWS / severity / escalation are meaningful;"
                  " the Diagnosis head was trained with symptoms.")

    for i in range(min(a.json_first, len(X))):
        pid = out["Patient_ID"].iloc[i]
        payload = {"patient_id": int(pid) if str(pid).isdigit() else str(pid), **explain_row(models, X.iloc[[i]])}
        print(json.dumps(payload, indent=2))

import sys
import json
import pickle
import numpy as np
import pandas as pd

SYMPTOMS = ["Fever", "Cough", "Fatigue", "Headache", "Body ache",
            "Sore throat", "Runny nose", "Shortness of breath"]
CLASSES = ["Healthy", "Cold", "Flu", "Bronchitis", "Pneumonia"]
SEV_CLASSES = ['Mild', 'Moderate', 'Severe']
PLAN_CLASSES = ['Hospitalization and medication', 'Medication and rest', 'Rest and fluids']
FEATS = ['Age', 'Male', 'sym_Fever', 'sym_Cough', 'sym_Fatigue', 'sym_Headache', 'sym_Body_ache', 
         'sym_Sore_throat', 'sym_Runny_nose', 'sym_Shortness_of_breath', 'HR', 'Temp', 'SpO2', 
         'SBP', 'DBP', 'pulse_pressure', 'fever_flag', 'high_fever_flag', 'tachycardia_flag', 
         'hypoxia_flag', 'hypertension_flag', 'n_resp_symptoms']

def make_features(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["Age"] = d["Age"]
    X["Male"] = (d["Gender"] == "Male").astype(int)
    for s in SYMPTOMS:
        X["sym_" + s.replace(" ", "_")] = (
            (d["Symptom_1"] == s) | (d["Symptom_2"] == s) | (d["Symptom_3"] == s)).astype(int)
    X["HR"] = d["Heart_Rate_bpm"]
    X["Temp"] = d["Body_Temperature_C"]
    X["SpO2"] = d["Oxygen_Saturation_%"]
    bp = d["Blood_Pressure_mmHg"].astype(str).str.split("/", expand=True).astype(float)
    X["SBP"], X["DBP"] = bp[0], bp[1]
    X["pulse_pressure"] = X.SBP - X.DBP
    X["fever_flag"] = (X.Temp >= 38.0).astype(int)
    X["high_fever_flag"] = (X.Temp >= 39.0).astype(int)
    X["tachycardia_flag"] = (X.HR > 100).astype(int)
    X["hypoxia_flag"] = (X.SpO2 <= 94).astype(int)
    X["hypertension_flag"] = ((X.SBP >= 140) | (X.DBP >= 90)).astype(int)
    X["n_resp_symptoms"] = X[["sym_Cough", "sym_Shortness_of_breath",
                              "sym_Sore_throat", "sym_Runny_nose"]].sum(axis=1)
    return X

def news2_like(r):
    s = 0
    spo2, hr, t, sbp = r["SpO2"], r["HR"], r["Temp"], r["SBP"]
    s += 3 if spo2 <= 91 else 2 if spo2 <= 93 else 1 if spo2 <= 95 else 0
    s += 3 if hr >= 131 else 2 if hr >= 111 else 1 if (hr >= 91 or hr <= 50) else 0
    s += 2 if t >= 39.1 else 1 if (t >= 38.1 or t <= 36.0) else 0
    s += 3 if sbp <= 90 else 2 if sbp <= 100 else 1 if sbp <= 110 else 3 if sbp >= 220 else 0
    s += 2 * int(r["sym_Shortness_of_breath"])
    return s

def escalate(p_diag, p_severe, ews, t_pn=0.15, t_conf=0.60, t_sev=0.40, t_ews=5):
    return ((p_diag[:, 4] >= t_pn) | (p_diag.max(1) < t_conf) |
            (p_severe >= t_sev) | (ews >= t_ews))

# Main inference script
if __name__ == "__main__":
    # Default values for demo sample
    sample_dict = {
        "Age": 74,
        "Gender": "Male",
        "Symptom_1": "Fatigue",
        "Symptom_2": "Sore throat",
        "Symptom_3": "Fever",
        "Heart_Rate_bpm": 69,
        "Body_Temperature_C": 39.4,
        "Blood_Pressure_mmHg": "132/91",
        "Oxygen_Saturation_%": 94
    }

    # Load models
    with open('final_diag.pkl', 'rb') as f: final_diag = pickle.load(f)
    with open('final_sev.pkl', 'rb') as f: final_sev = pickle.load(f)
    with open('final_plan.pkl', 'rb') as f: final_plan = pickle.load(f)
    with open('explainer.pkl', 'rb') as f: explainer = pickle.load(f)

    # Format as a single-row DataFrame
    df_patient = pd.DataFrame([sample_dict])
    x = make_features(df_patient)
    
    # Model runs
    p = final_diag.predict_proba(x[FEATS])[0]
    ps = final_sev.predict_proba(x[FEATS])[0]
    pp = final_plan.predict_proba(x[FEATS])[0]
    ews = news2_like(x.iloc[0])
    dx = CLASSES[int(p.argmax())]
    
    # SHAP Explanations
    shp = explainer.shap_values(x[FEATS])
    shp = np.array(shp)[int(p.argmax())][0] if isinstance(shp, list) else shp[0, :, int(p.argmax())]
    top = np.argsort(-np.abs(shp))[:3]
    expl = []
    for i in top:
        f_name = FEATS[i]
        v = x[FEATS].iloc[0, i]
        expl.append(f"{f_name} = {v:g} ({'raises' if shp[i] > 0 else 'lowers'} likelihood of {dx})")
        
    out = {
        "prediction": {
            "diagnosis": dx,
            "probabilities": {c: round(float(q), 3) for c, q in zip(CLASSES, p)},
            "severity": SEV_CLASSES[int(ps.argmax())],
            "care_pathway": PLAN_CLASSES[int(pp.argmax())],
            "escalate_to_clinician": bool(escalate(p[None], np.array([ps[2]]), np.array([ews]))[0]),
        },
        "early_warning_score": int(ews),
        "explanation": expl,
        "disclaimer": "Decision-support only. Not a medical diagnosis.",
    }
    print(json.dumps(out, indent=2))

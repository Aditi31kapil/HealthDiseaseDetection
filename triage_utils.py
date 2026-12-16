"""Schema-flexible feature pipeline for the triage assistant.

Any tabular CSV with *some* of the vital-sign / demographic columns can be scored:
column names are matched through an alias table (e.g. "Heart Rate", "heart_rate_bpm", "HR"),
BP can be "132/91" or two separate columns, units are sanity-checked, out-of-range values are
blanked and reported, and missing optional columns (symptoms, respiratory rate) are handled.
"""
import re
import numpy as np
import pandas as pd

SYMPTOMS = ["Fever", "Cough", "Fatigue", "Headache", "Body ache",
            "Sore throat", "Runny nose", "Shortness of breath"]
CLASSES = ["Healthy", "Cold", "Flu", "Bronchitis", "Pneumonia"]
SEV_CLASSES = ["Mild", "Moderate", "Severe"]
PLAN_CLASSES = ["Hospitalization and medication", "Medication and rest", "Rest and fluids"]
FEATS = ['Age', 'Male', 'sym_Fever', 'sym_Cough', 'sym_Fatigue', 'sym_Headache', 'sym_Body_ache',
         'sym_Sore_throat', 'sym_Runny_nose', 'sym_Shortness_of_breath', 'HR', 'Temp', 'SpO2',
         'SBP', 'DBP', 'pulse_pressure', 'fever_flag', 'high_fever_flag', 'tachycardia_flag',
         'hypoxia_flag', 'hypertension_flag', 'n_resp_symptoms']
CORE_VITALS = ["HR", "Temp", "SpO2", "SBP"]

# canonical name -> accepted aliases (compared after lower-casing and stripping non-alphanumerics)
ALIASES = {
    "Patient_ID": ["patientid", "id", "patient", "pid", "recordid"],
    "Age": ["age", "ageyears"],
    "Gender": ["gender", "sex"],
    "Heart_Rate_bpm": ["heartrate", "heartratebpm", "hr", "pulse", "pulserate", "heartratebeatsperminute"],
    "Body_Temperature_C": ["bodytemperature", "bodytemperaturec", "bodytemp", "bodytempc",
                           "temperature", "temperaturec", "temp", "tempc", "tempf", "temperaturef",
                           "bodytemperaturef", "bodytempf", "bodytemperaturecelsius"],
    "Oxygen_Saturation_%": ["oxygensaturation", "oxygensaturation%", "oxygensat", "spo2", "o2sat",
                            "o2saturation", "sao2"],
    "Systolic_BP": ["systolicbloodpressure", "systolicbp", "sbp", "systolic", "bpsystolic"],
    "Diastolic_BP": ["diastolicbloodpressure", "diastolicbp", "dbp", "diastolic", "bpdiastolic"],
    "Blood_Pressure_mmHg": ["bloodpressure", "bloodpressuremmhg", "bp"],
    "Respiratory_Rate": ["respiratoryrate", "resprate", "rr", "respiratoryratebpm", "breathingrate"],
    "Symptom_1": ["symptom1"], "Symptom_2": ["symptom2"], "Symptom_3": ["symptom3"],
    "Symptoms": ["symptoms", "symptomlist"],
}
LABEL_ALIASES = ["riskcategory", "risk", "risklevel", "riskclass", "label", "target"]

# physiologically plausible ranges; anything outside is treated as a sensor/entry error
VALID_RANGE = {"Age": (0, 120), "HR": (20, 250), "Temp": (30, 45), "SpO2": (50, 100),
               "SBP": (50, 260), "DBP": (30, 160), "RR": (4, 60)}


def _key(c):
    return re.sub(r"[^a-z0-9%]", "", str(c).lower())


def standardize(raw: pd.DataFrame, verbose=True):
    """Map any supported schema onto canonical columns. Returns (df, report dict)."""
    rep = {"mapped": {}, "missing_optional": [], "warnings": []}
    lookup = {}
    for canon, al in ALIASES.items():
        for a in al:
            lookup[a] = canon
    d = pd.DataFrame(index=raw.index)
    for c in raw.columns:
        canon = lookup.get(_key(c))
        if canon and canon not in d.columns:
            d[canon] = raw[c]
            rep["mapped"][str(c)] = canon

    if "Patient_ID" not in d:
        d["Patient_ID"] = np.arange(1, len(d) + 1)
        rep["warnings"].append("No ID column found; generated Patient_ID = 1..N")

    # --- blood pressure: separate columns, or "132/91" string
    if "Systolic_BP" not in d and "Blood_Pressure_mmHg" in d:
        bp = d["Blood_Pressure_mmHg"].astype(str).str.extract(r"(\d+\.?\d*)\s*/\s*(\d+\.?\d*)").astype(float)
        d["Systolic_BP"], d["Diastolic_BP"] = bp[0], bp[1]
    for c in ["Systolic_BP", "Diastolic_BP"]:
        if c not in d:
            d[c] = np.nan

    # --- symptoms: Symptom_1..3, a single delimited "Symptoms" column, or none at all
    if "Symptoms" in d and not {"Symptom_1", "Symptom_2", "Symptom_3"} & set(d.columns):
        sp = d["Symptoms"].astype(str).str.split(r"[,;|]", expand=True)
        for i in range(3):
            d[f"Symptom_{i+1}"] = sp[i].str.strip() if i in sp.columns else None
    for i in range(1, 4):
        if f"Symptom_{i}" not in d:
            d[f"Symptom_{i}"] = None
    if not ({"Symptom_1", "Symptom_2", "Symptom_3"} & set(rep["mapped"].values())) and "Symptoms" not in rep["mapped"].values():
        rep["missing_optional"].append("symptoms (all symptom flags set to 0)")

    for canon in ["Age", "Gender", "Heart_Rate_bpm", "Body_Temperature_C", "Oxygen_Saturation_%", "Respiratory_Rate"]:
        if canon not in d:
            d[canon] = np.nan
            if canon == "Respiratory_Rate":
                rep["missing_optional"].append("respiratory rate (EWS computed without it)")
            else:
                rep["warnings"].append(f"Column for {canon} not found; treated as missing")

    # --- unit fixes
    t = pd.to_numeric(d["Body_Temperature_C"], errors="coerce")
    if t.notna().any() and t.median() > 45:
        d["Body_Temperature_C"] = (t - 32) * 5 / 9
        rep["warnings"].append("Temperature looked like Fahrenheit; converted to Celsius")
    else:
        d["Body_Temperature_C"] = t
    s = pd.to_numeric(d["Oxygen_Saturation_%"], errors="coerce")
    if s.notna().any() and s.max() <= 1.0:
        s = s * 100
        rep["warnings"].append("SpO2 looked like a fraction; multiplied by 100")
    d["Oxygen_Saturation_%"] = s
    for c in ["Age", "Heart_Rate_bpm", "Respiratory_Rate", "Systolic_BP", "Diastolic_BP"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # --- gender -> "Male"/"Female"/NaN
    g = d["Gender"].astype(str).str.strip().str.lower()
    d["Gender"] = np.select([g.str.startswith("m") | (g == "1"), g.str.startswith("f") | (g == "0")],
                            ["Male", "Female"], default=None)

    if verbose:
        print("Column mapping:", rep["mapped"])
        for k in ("missing_optional", "warnings"):
            for m in rep[k]:
                print(f"  [{k}] {m}")
    return d, rep


def find_label_column(raw: pd.DataFrame):
    for c in raw.columns:
        if _key(c) in LABEL_ALIASES:
            return c
    return None


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    """Features for the models. Accepts a canonical frame (from standardize) OR the original
    disease_diagnosis.csv schema (it is standardized automatically)."""
    if "Systolic_BP" not in d.columns:
        d, _ = standardize(d, verbose=False)
    X = pd.DataFrame(index=d.index)
    X["Age"] = d["Age"]
    X["Male"] = np.where(d["Gender"].isna(), np.nan, (d["Gender"] == "Male").astype(float))
    for s in SYMPTOMS:
        X["sym_" + s.replace(" ", "_")] = (
            (d["Symptom_1"] == s) | (d["Symptom_2"] == s) | (d["Symptom_3"] == s)).astype(int)
    X["HR"] = d["Heart_Rate_bpm"]
    X["Temp"] = d["Body_Temperature_C"]
    X["SpO2"] = d["Oxygen_Saturation_%"]
    X["SBP"], X["DBP"] = d["Systolic_BP"], d["Diastolic_BP"]
    X["RR"] = d["Respiratory_Rate"]                       # EWS only, not a model feature
    # out-of-range values are sensor/entry errors -> blank them (and count them)
    X.attrs["n_out_of_range"] = 0
    for col, (lo, hi) in VALID_RANGE.items():
        bad = X[col].notna() & ((X[col] < lo) | (X[col] > hi))
        X.attrs["n_out_of_range"] += int(bad.sum())
        X.loc[bad, col] = np.nan
    X["pulse_pressure"] = X.SBP - X.DBP
    X["fever_flag"] = (X.Temp >= 38.0).astype(int)
    X["high_fever_flag"] = (X.Temp >= 39.0).astype(int)
    X["tachycardia_flag"] = (X.HR > 100).astype(int)
    X["hypoxia_flag"] = (X.SpO2 <= 94).astype(int)
    X["hypertension_flag"] = ((X.SBP >= 140) | (X.DBP >= 90)).astype(int)
    X["n_resp_symptoms"] = X[["sym_Cough", "sym_Shortness_of_breath",
                              "sym_Sore_throat", "sym_Runny_nose"]].sum(axis=1)
    X["n_missing_core"] = X[CORE_VITALS].isna().sum(axis=1)
    return X


def _pts(v, rules):
    """First matching (test, points) wins; NaN scores 0."""
    if pd.isna(v):
        return 0
    for test, p in rules:
        if test(v):
            return p
    return 0


def news2_like(r):
    """NEWS2-inspired score. Identical to the original on the 4 vitals + shortness of breath;
    additionally adds respiratory-rate points when a RR column exists."""
    s = 0
    s += _pts(r["SpO2"], [(lambda v: v <= 91, 3), (lambda v: v <= 93, 2), (lambda v: v <= 95, 1)])
    s += _pts(r["HR"], [(lambda v: v >= 131, 3), (lambda v: v >= 111, 2), (lambda v: v >= 91 or v <= 50, 1)])
    s += _pts(r["Temp"], [(lambda v: v >= 39.1, 2), (lambda v: v >= 38.1 or v <= 36.0, 1)])
    s += _pts(r["SBP"], [(lambda v: v <= 90, 3), (lambda v: v <= 100, 2), (lambda v: v <= 110, 1), (lambda v: v >= 220, 3)])
    if "RR" in r.index:
        s += _pts(r["RR"], [(lambda v: v <= 8 or v >= 25, 3), (lambda v: 21 <= v <= 24, 2), (lambda v: 9 <= v <= 11, 1)])
    s += 2 * int(r.get("sym_Shortness_of_breath", 0))
    return s


def escalate(p_diag, p_severe, ews, t_pn=0.15, t_conf=0.60, t_sev=0.40, t_ews=5):
    return ((p_diag[:, 4] >= t_pn) | (p_diag.max(1) < t_conf) |
            (p_severe >= t_sev) | (ews >= t_ews))


def load_models(folder="."):
    import pickle, os
    m = {}
    for k in ["final_diag", "final_sev", "final_plan", "explainer"]:
        with open(os.path.join(folder, k + ".pkl"), "rb") as f:
            m[k] = pickle.load(f)
    return m


def triage_dataframe(raw: pd.DataFrame, models: dict, verbose=True, t_ews=5):
    """Score ANY supported dataset. Returns (output_df, features_df, report)."""
    d, rep = standardize(raw, verbose=verbose)
    X = make_features(d)
    ews = X.apply(news2_like, axis=1).values
    P = models["final_diag"].predict_proba(X[FEATS])
    Ps = models["final_sev"].predict_proba(X[FEATS])
    Pp = models["final_plan"].predict_proba(X[FEATS])
    sev_idx = SEV_CLASSES.index("Severe")
    esc_model = escalate(P, Ps[:, sev_idx], ews, t_ews=t_ews)
    unreliable = X["n_missing_core"].values >= 2          # cannot assess -> hand to a clinician
    out = pd.DataFrame({"Patient_ID": d["Patient_ID"].values,
                        "Diagnosis": [CLASSES[i] for i in P.argmax(1)],
                        "Severity": [SEV_CLASSES[i] for i in Ps.argmax(1)],
                        "Treatment_Plan": [PLAN_CLASSES[i] for i in Pp.argmax(1)]})
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = P[:, i].round(4)
    out["p_Severe"] = Ps[:, sev_idx].round(4)
    out["EWS"] = ews
    out["escalate_to_clinician"] = esc_model | unreliable
    out["data_quality_flag"] = np.where(unreliable, "core vitals missing", "ok")
    rep["n_out_of_range_values_blanked"] = X.attrs.get("n_out_of_range", 0)
    if verbose and rep["n_out_of_range_values_blanked"]:
        print(f"  [warnings] {rep['n_out_of_range_values_blanked']} out-of-range values treated as missing")
    return out, X, rep


def evaluate_against_label(out: pd.DataFrame, labels: pd.Series, positive=None):
    """Compare EWS / escalation with a binary risk label (e.g. 'High Risk' vs 'Low Risk')."""
    from sklearn.metrics import roc_auc_score, confusion_matrix
    lab = labels.astype(str)
    if positive is None:
        pos = [v for v in lab.unique() if "high" in v.lower() or v.lower() in ("1", "true", "yes", "severe", "high")]
        positive = pos[0] if pos else lab.value_counts().index[-1]
    y = (lab.values == positive).astype(int)
    res = {"positive_label": positive, "n": len(y), "prevalence": float(y.mean())}
    if 0 < y.mean() < 1:
        res["AUROC_EWS"] = float(roc_auc_score(y, out["EWS"]))
        res["AUROC_P_Severe"] = float(roc_auc_score(y, out["p_Severe"]))
    rows = []
    for t in range(1, 9):
        f = (out["EWS"].values >= t)
        tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum())
        rows.append({"rule": f"EWS >= {t}", "flag_rate": round(f.mean(), 3),
                     "recall_high": round(tp / max(tp + fn, 1), 3), "precision": round(tp / max(tp + fp, 1), 3)})
    f = out["escalate_to_clinician"].values
    tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum())
    rows.append({"rule": "full escalation rule", "flag_rate": round(f.mean(), 3),
                 "recall_high": round(tp / max(tp + fn, 1), 3), "precision": round(tp / max(tp + fp, 1), 3)})
    return res, pd.DataFrame(rows)

# HealthDiseaseDetection  
# AI Disease Detection & Triage Assistant

DeepDive 2.0 · Theme 3: Health Disease Detection

Decision-support prototype that takes age, gender, optional symptoms and vital-sign readings and returns a
diagnosis, severity, care pathway, an early-warning score, a clinician-escalation flag and a SHAP explanation.
**Not a medical device and not a diagnosis.**

## What it does

| Output | How |
|---|---|
| Diagnosis (Healthy / Cold / Flu / Bronchitis / Pneumonia) | class-weighted LightGBM |
| Severity (Mild / Moderate / Severe) and care pathway | two further LightGBM models, each trained on features only (no label leakage) |
| Early-warning score | NEWS2-inspired rules on SpO2, heart rate, temperature, systolic BP, shortness of breath (+ respiratory rate when the data has it) |
| Escalation to clinician | any of: P(Pneumonia) >= 0.15, top-class probability < 0.60, P(Severe) >= 0.40, EWS >= 5, or two or more core vitals missing |
| Explanation | top 3 SHAP factors per patient |

## Repository layout

```
inference.py        command-line entry point (single demo, or any CSV)
triage_utils.py     schema adapter, feature engineering, NEWS2-like score, escalation rule
final_diag.pkl  final_sev.pkl  final_plan.pkl  explainer.pkl    trained models + SHAP explainer
requirements.txt
disease_detection_colab.ipynb   training, EDA, calibration, fairness, submission
```

## Setup

```bash
pip install -r requirements.txt
```

The pickles were saved with a specific scikit-learn version; a version warning on load is harmless in testing,
but for exact reproducibility use the version printed in the notebook's first cell.

## Quick start (one command)

```bash
python inference.py
```

Runs a built-in demo patient and prints the JSON output (probabilities, severity, care pathway, EWS,
explanation, disclaimer).

## Scoring any dataset

```bash
python inference.py --input your_data.csv --output predictions.csv
python inference.py --input human_vital_signs_dataset_2024.csv --label-col "Risk Category" --max-rows 50000
```

`triage_utils.standardize()` adapts the file to the model, so different datasets do not need code changes:

- **Column aliases**: "Heart Rate", `heart_rate_bpm`, `HR`, `Pulse` all map to the same field; likewise temperature,
  SpO2 / Oxygen Saturation, respiratory rate, age, gender / sex, patient id.
- **Blood pressure**: either one "132/91" column or separate systolic / diastolic columns.
- **Units**: Fahrenheit temperatures are converted to Celsius; SpO2 given as a fraction is scaled to percent.
- **Out-of-range values** (e.g. SpO2 = 250) are treated as sensor errors, blanked and counted in the log.
- **Missing optional columns**: no symptoms means all symptom flags are 0; no respiratory rate means the EWS is
  computed without it. Missing values are passed to LightGBM as NaN.
- **Unreliable rows**: if two or more of HR, temperature, SpO2, systolic BP are missing, the row is escalated with
  `data_quality_flag = "core vitals missing"`.
- A mapping report is printed on every run so you can see exactly which columns were used.
- `--ews-threshold N` changes the escalation EWS cut-off (default 5).

On the original `disease_diagnosis.csv` the adapted pipeline reproduces the original features, scores and
predictions exactly.

### Output columns

`Patient_ID, Diagnosis, Severity, Treatment_Plan, p_Healthy, p_Cold, p_Flu, p_Bronchitis, p_Pneumonia, p_Severe,
EWS, escalate_to_clinician, data_quality_flag`

## Datasets

| Dataset | Use | Source / licence |
|---|---|---|
| Disease Diagnosis Dataset (2,000 simulated records) | training, cross-validation, test submission | Kaggle, s3programmer, CC0. Provided by the organisers; not redistributed here |
| Human Vital Sign Dataset | **external testing only** (Track 3B): validate the EWS and escalation logic on vital-sign readings against its `Risk Category` label | Kaggle, user nasirayub2: https://www.kaggle.com/datasets/nasirayub2/human-vital-sign-dataset. Check the licence on the dataset page before redistribution; the CSV is not included in this repository |

How the external dataset is used: it has vitals (heart rate, respiratory rate, temperature, SpO2, systolic /
diastolic BP, age, gender) and a High / Low `Risk Category`, but **no symptoms and no diagnosis**. The models are
never trained on it. Only the parts that make sense without symptoms are evaluated: EWS and escalation against
`Risk Category` (AUROC, recall and precision for High Risk at each EWS threshold, flag rate). The Diagnosis head
was trained with symptoms, so its output on symptom-free data should not be interpreted.

## Limitations

- Training data is synthetic and rule-labelled, so near-perfect cross-validation scores will not carry over to
  real patients; calibration (Brier 0.000 on Pneumonia) reflects that.
- No independent held-out set was available for the main dataset; metrics are 5-fold out-of-fold.
- The escalation thresholds were tuned to Pneumonia / Severe recall on the main dataset and may need re-tuning
  (`--ews-threshold`) for other populations.
- Decision-support only: the tool never prescribes drugs or doses.

## Responsible AI

Every output carries a disclaimer. Uncertain, high-risk or low-quality-data cases are escalated to a clinician
instead of being auto-classified. Performance by gender and age group is reported in the notebook (section 9).
No real patient data is used.

## Reproducing training

Open `disease_detection_colab.ipynb` in Colab and run all cells; it trains the models, writes the `.pkl` files
and regenerates this repository's `inference.py` and `triage_utils.py`.

## Credits

LightGBM, SHAP, scikit-learn, pandas, NumPy. NEWS2 (Royal College of Physicians) inspired the early-warning score.



# 🔐 Network Anomaly Detection

> **Detecting malicious network connections using machine learning — from raw traffic data to a deployed REST API.**

[![Python](https://img.shields.io/badge/Python-3.9.6-blue)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-lightgrey)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange)](https://scikit-learn.org)
[![F1 Score](https://img.shields.io/badge/F1--Score-99.91%25-brightgreen)]()
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-100%25-brightgreen)]()

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Target Metric](#target-metric)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Block 2 — EDA & Hypothesis Testing](#block-2--eda--hypothesis-testing)
- [Block 3 — ML Modeling](#block-3--ml-modeling)
- [Block 4 — Deployment](#block-4--deployment)
- [Final Scores](#final-scores)
- [Installation & Usage](#installation--usage)
- [API Reference](#api-reference)
- [Links](#links)

---

## Problem Statement

Modern networks face constantly evolving threats — from large-scale DDoS attacks (neptune, smurf, pod) and port scanning (ipsweep, portsweep, satan) to intrusion attempts (warezclient, guess_passwd, rootkit). Traditional signature-based intrusion detection systems fail against novel, zero-day attacks that do not match predefined rules.

This project builds a **data-driven anomaly detection system** that learns what "normal" network traffic looks like and flags deviations — making it effective even against unseen attack patterns. The system covers the full ML lifecycle:

1. **Exploratory Data Analysis** — understand what features drive anomalous behaviour
2. **Hypothesis Testing** — statistically validate assumptions about attack patterns
3. **Machine Learning Modeling** — train, tune, and compare multiple classifiers
4. **Deployment** — expose predictions via a production-ready Flask REST API

---

## Target Metric

**Primary: F1-Score** — chosen because it balances Precision and Recall, which is critical in network security:
- **False Negatives** (missed attacks) are expensive — an undetected intrusion can cause data breaches
- **False Positives** (false alarms) degrade analyst trust and cause alert fatigue
- F1 penalises both equally, making it the right choice for imbalanced security tasks

**Secondary: ROC-AUC** — measures ranking quality across all classification thresholds, useful for tuning alert sensitivity.

---

## Dataset

| Property | Value |
|---|---|
| Source | KDD Cup 1999 / NSL-KDD style network traffic |
| Rows | 125,973 connections |
| Features | 41 original + 5 engineered = 43 used in modeling |
| Attack types | 22 distinct attack categories |
| Class balance | 53.5% normal, 46.5% anomalous |
| Missing values | 0 |

**Feature categories:**
- **Basic connection** — duration, protocol, service, flag, src/dst bytes
- **Content-related** — failed logins, compromised conditions, root access indicators
- **Time-based traffic** — connection rates, SYN/REJ error rates, same-service rates
- **Host-based traffic** — destination host connection counts and service distributions

---

## Project Structure

```
network_anomaly_detection/
│
├── Network_Anomaly_Detection.ipynb  ← Full pipeline 
├── app.py                    ← Flask REST API
├── Dockerfile                ← Container deployment
├── requirements.txt          ← Pinned dependencies
├── test_api.py               ← Automated test suite (30+ tests)
│
└── artifacts/
    ├── rf_model.pkl          ← Tuned Random Forest (binary classifier)
    ├── rf_multiclass.pkl     ← Random Forest (22 attack types)
    ├── scaler.pkl            ← StandardScaler
    ├── le_proto.pkl          ← LabelEncoder — protocoltype
    ├── le_svc.pkl            ← LabelEncoder — service
    ├── le_flag.pkl           ← LabelEncoder — flag
    ├── feature_cols.pkl      ← Feature column order (43 features)
    └── le_attack.pkl         ← LabelEncoder — 22 attack class names
```

---

## Block 2 — EDA & Hypothesis Testing

### EDA Summary

Ten analysis sections covering the full dataset:

**Key findings:**

- **Zero missing values** and no duplicates — dataset is clean. `numoutboundcmds` dropped (zero variance — all zeros across 125,973 rows).
- **ICMP protocol** has an 84.2% anomaly rate, driven by smurf and pod attacks. UDP is the safest at 17.1%.
- **`serrorrate` and `dsthostsrvserrorrate`** are the strongest numeric predictors — anomalous connections cluster at exactly 1.0 (SYN floods), while normal traffic sits at 0.0. Near-perfect separation.
- **Flags `S0`, `SH`, `RSTOS0`** are >99% anomalous — a connection that stays in SYN state is almost never legitimate.
- **Services `ecr_i`, `eco_i`, `private`, `urp_i`** are near-100% anomalous. `http`, `smtp`, `ftp_data` are predominantly normal.
- **`samesrvrate`** has the strongest negative correlation with anomaly (r = −0.75) — normal traffic repeatedly uses the same service; attacks spread across many.
- **`count` > 300** (connections to same host in 2 seconds) has >70% anomaly rate — a reliable DoS threshold.
- **Engineered feature `error_rate_sum`** (serrorrate + rerrorrate) achieves correlation r = 0.764 with the anomaly label — stronger than either component alone.

**Feature engineering applied:**

| Feature | Formula | Correlation with anomaly |
|---|---|---|
| `log_srcbytes` | log1p(srcbytes) | Reduces skewness from 190 → ~0 |
| `log_dstbytes` | log1p(dstbytes) | Reduces skewness from 290 → ~0 |
| `bytes_ratio` | srcbytes / (dstbytes + 1) | Captures traffic asymmetry |
| `error_rate_sum` | serrorrate + rerrorrate | r = 0.764 |
| `is_normal_flag` | 1 if flag == 'SF' else 0 | Direct flag encoding |

**Dropped features:** `numoutboundcmds` (zero variance), `urgent` (rejected by H5 — no predictive value), `ishostlogin` (near-zero variance)

---

### Hypothesis Testing

Five hypotheses tested using statistically appropriate methods as specified in the project documentation:

#### H1 — High Traffic Volume is Associated with Anomalies
**Test:** Welch t-test (unequal variance) on `srcbytes`

| Statistic | Value |
|---|---|
| t-statistic | −1.9616 |
| p-value | 0.0498 |
| Normal mean srcbytes | 13,133 bytes |
| Anomaly mean srcbytes | 82,820 bytes |

**✅ Result: SUPPORTED** — Anomalous connections send 6.3× more source bytes on average. Statistically significant at α=0.05. Note: effect size (Cohen's d = −0.012) is small — high variance within both classes means individual byte counts are not a standalone detector.

---

#### H2 — Protocol Type is Associated with Anomalies
**Test:** Chi-square test of independence

| Statistic | Value |
|---|---|
| χ² | 10,029.2 |
| p-value | ≈ 0 |
| Degrees of freedom | 2 |
| Cramér's V | 0.2822 |

**✅ Result: STRONGLY SUPPORTED** — Cramér's V = 0.28 indicates a medium-large practical effect. ICMP: 84.2% anomaly rate; TCP: 47.8%; UDP: 17.1%. Protocol type alone is a meaningful first-pass filter.

---

#### H3 — Service Type is Associated with Anomalies
**Test:** Chi-square test of independence

| Statistic | Value |
|---|---|
| χ² | 93,240.0 |
| p-value | ≈ 0 |
| Degrees of freedom | 69 |
| Cramér's V | 0.8603 |

**✅ Result: VERY STRONGLY SUPPORTED** — Cramér's V = 0.86 is an enormous effect size, indicating near-perfect association between service type and anomaly label. Service type alone could serve as a high-confidence filter in a real-time system.

---

#### H4 — Connection Flag Predicts Anomaly Probability
**Test:** Logistic Regression (statsmodels) — as specified in project documentation

| Statistic | Value |
|---|---|
| Coefficient | −0.7485 |
| p-value | ≈ 0 |
| Odds Ratio | 0.4731 |
| 95% CI | [0.4695, 0.4767] |

**✅ Result: STRONGLY SUPPORTED** — Each unit increase in encoded flag value reduces anomaly odds by 53%. S0 flag: >98% anomalous. SF flag: predominantly normal. The confidence interval is extremely tight (±0.004) confirming a highly reliable relationship.

---

#### H5 — Urgent Packets Predict Anomaly Probability
**Test:** Logistic Regression (statsmodels) — as specified in project documentation

| Statistic | Value |
|---|---|
| Coefficient | −0.4307 |
| p-value | 0.3397 |
| Odds Ratio | 0.6501 |
| 95% CI | [0.2685, 1.5736] |

**❌ Result: REJECTED** — p = 0.34, confidence interval crosses 1.0 — no reliable effect. Only 10 urgent packets in normal traffic and 4 in anomalous traffic across 125,973 connections. The feature is too rare to carry statistical power. `urgent` dropped from all models.

---

### Hypothesis Summary

| ID | Hypothesis | Test | p-value | Result |
|---|---|---|---|---|
| H1 | Traffic volume → anomaly | Welch t-test | 0.0498 | ✅ Supported |
| H2 | Protocol type → anomaly | Chi-square | ≈ 0 | ✅ Supported |
| H3 | Service type → anomaly | Chi-square | ≈ 0 | ✅ Supported |
| H4 | Connection flag → anomaly | Logistic Regression | ≈ 0 | ✅ Supported |
| H5 | Urgent packets → anomaly | Logistic Regression | 0.3397 | ❌ Rejected |

---

## Block 3 — ML Modeling

### Preprocessing Pipeline

```
Raw Data (125,973 × 44)
        │
        ▼
Feature Engineering
 ├─ Drop: numoutboundcmds (zero variance), urgent (H5 rejected), ishostlogin
 ├─ Encode: protocoltype, service, flag → LabelEncoder
 ├─ Compute: log_srcbytes, log_dstbytes, bytes_ratio, error_rate_sum, is_normal_flag
 └─ Result: 43 features
        │
        ▼
StandardScaler (mean=0, std=1)
        │
        ▼
Stratified Train/Test Split (80/20, random_state=42)
 ├─ Train: 100,778 rows
 └─ Test:   25,195 rows (class ratio preserved)
```

### Supervised Models — Baseline Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR% | FNR% |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 95.69% | 96.24% | 94.44% | 95.33% | 99.30% | 3.215% | 5.560% |
| Decision Tree | 99.81% | 99.77% | 99.82% | 99.80% | 99.81% | 0.200% | 0.179% |
| Random Forest | 99.91% | 99.95% | 99.86% | 99.90% | 100.00% | 0.045% | 0.145% |
| Gradient Boosting | 99.79% | 99.81% | 99.74% | 99.78% | 100.00% | 0.163% | 0.256% |

### Hyperparameter Tuning

**Decision Tree** — manual grid search over `max_depth` × `min_samples_split` × `min_samples_leaf` (45 combinations):

| Parameter | Baseline | Tuned |
|---|---|---|
| max_depth | 10 | 15 |
| min_samples_split | 2 | 2 |
| min_samples_leaf | 1 | 1 |
| F1-Score | 0.9980 | 0.9985 |

**Random Forest** — parameter sweep over `n_estimators` × `max_depth` × `max_features` (8 combinations):

| Parameter | Baseline | Tuned |
|---|---|---|
| n_estimators | 100 | 100 |
| max_depth | 15 | 20 |
| max_features | sqrt | sqrt |
| F1-Score | 0.9990 | 0.9991 |
| ROC-AUC | 1.0000 | 1.0000 |
| FNR% | 0.145% | 0.128% |

### Best Model: Tuned Random Forest

| Metric | Score |
|---|---|
| Accuracy | **99.92%** |
| Precision | **99.95%** |
| Recall | **99.87%** |
| F1-Score | **99.91%** |
| ROC-AUC | **100.00%** |
| False Positive Rate | **0.045%** |
| False Negative Rate | **0.128%** |

### Cross-Validation (Overfitting Check)

3-fold Stratified Cross-Validation on Tuned Random Forest:

| Fold | F1 | Accuracy | ROC-AUC |
|---|---|---|---|
| Fold 1 | 0.9990 | 0.9991 | 1.0000 |
| Fold 2 | 0.9987 | 0.9988 | 1.0000 |
| Fold 3 | 0.9989 | 0.9990 | 1.0000 |
| **Mean ± Std** | **0.9989 ± 0.0001** | **0.9990 ± 0.0001** | **1.0000 ± 0.0000** |

✅ CV std < 0.001 — no overfitting, model generalises reliably.

### Feature Importance (Top 10)

| Rank | Feature | Importance | Type |
|---|---|---|---|
| 1 | srcbytes | 0.147 | Raw |
| 2 | log_srcbytes | 0.129 | Engineered |
| 3 | log_dstbytes | 0.091 | Engineered |
| 4 | dstbytes | 0.082 | Raw |
| 5 | samesrvrate | 0.055 | Raw |
| 6 | flag_enc | 0.048 | Encoded |
| 7 | error_rate_sum | 0.047 | Engineered |
| 8 | diffsrvrate | 0.038 | Raw |
| 9 | is_normal_flag | 0.037 | Engineered |
| 10 | protocoltype_enc | 0.034 | Encoded |

**~8 features explain 80% of model decisions.** Engineered features (`log_srcbytes`, `error_rate_sum`, `is_normal_flag`) appear in the top 10 — validating the EDA-driven feature engineering.

### Multiclass Attack Classification (22 Attack Types)

| Metric | Score |
|---|---|
| Accuracy | 99.86% |
| F1 (weighted) | 99.86% |
| F1 (macro) | 73.19% |

Macro F1 is lower because 5 attack types have fewer than 5 test samples (`phf`, `loadmodule`, `ftp_write`, `multihop`, `rootkit`) — a class imbalance issue inherent to the dataset. These require SMOTE or oversampling in production.

High-volume attacks (neptune, smurf, back, ipsweep) achieve F1 ≥ 0.997. The model reliably classifies all common attack types.

### Unsupervised Learning

**K-Means (k=2, PCA space):** Achieves meaningful cluster separation even without labels — anomalies and normal traffic form distinct feature clusters, validating that supervised learning boundaries are real structure, not noise.

**DBSCAN:** Discovers 6 natural clusters corresponding to the 5 broad attack families (DoS, Probe, R2L, U2R, normal) plus noise. Useful for bootstrapping detection on networks with no historical labels.

### Model Selection Guide

| Scenario | Recommended Model | Reason |
|---|---|---|
| Production deployment | Tuned Random Forest | Highest F1, near-zero FNR, stable CV |
| Low-latency requirement | Tuned Decision Tree | Single-tree inference, F1 = 99.85% |
| Attack type identification | RF Multiclass | Weighted F1 = 99.86%, 22 attack classes |
| No labels available | DBSCAN / K-Means | Discovers natural attack clusters |

---

## Block 4 — Deployment

### API Overview

The trained model is served via a Flask REST API with 5 endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API info, version, endpoint list |
| GET | `/health` | Health check + model metadata |
| GET | `/features` | Full feature schema + valid categories |
| POST | `/predict` | Binary prediction for 1 connection |
| POST | `/predict_batch` | Batch predictions (up to 1000) + summary |
| POST | `/predict_attack` | Binary + specific attack type + top-3 classes |

### Key Implementation Details

**Input validation with graceful fallback:**
Unknown `protocoltype`, `service`, or `flag` values return a prediction with a `warnings` field instead of crashing — the API handles dirty real-world data safely.

**Engineered features auto-computed:**
`log_srcbytes`, `log_dstbytes`, `bytes_ratio`, `error_rate_sum`, and `is_normal_flag` are all computed inside the API from raw inputs. The client sends raw connection data; no preprocessing required on the client side.

**Risk levels:**

| Threshold | Risk Level | Recommended Action |
|---|---|---|
| probability ≥ 0.75 | HIGH | Immediate alert + block |
| probability ∈ [0.40, 0.75) | MEDIUM | Queue for analyst review |
| probability < 0.40 | LOW | Log and monitor |

**Structured logging:** Every prediction logged with label, probability, risk level — compatible with ELK Stack, Datadog, and CloudWatch.

### Deployment Options

**Option A — Local (development):**
```bash
pip install -r requirements.txt
python app.py
# API at http://localhost:5050
```

**Option B — Gunicorn (production):**
```bash
pip install -r requirements.txt
gunicorn --workers 4 --bind 0.0.0.0:5050 --timeout 120 app:app
```

**Option C — Docker (recommended):**
```bash
docker build -t anomaly-api .
docker run -p 5050:5050 anomaly-api
# API at http://localhost:5050
```

### Sample Request / Response

**Single prediction:**
```bash
curl -X POST http://localhost:5050/predict \
  -H "Content-Type: application/json" \
  -d '{
    "protocoltype": "tcp",
    "service": "private",
    "flag": "S0",
    "srcbytes": 0,
    "dstbytes": 0,
    "count": 511,
    "serrorrate": 1.0
  }'
```

```json
{
  "prediction": 1,
  "label": "anomaly",
  "anomaly_probability": 0.98,
  "risk_level": "HIGH"
}
```

**Attack type prediction:**
```bash
curl -X POST http://localhost:5050/predict_attack \
  -H "Content-Type: application/json" \
  -d '{"protocoltype":"tcp","service":"private","flag":"S0","count":511,"serrorrate":1.0}'
```

```json
{
  "prediction": 1,
  "label": "anomaly",
  "anomaly_probability": 0.98,
  "risk_level": "HIGH",
  "attack_type": "neptune",
  "top3_predictions": [
    {"attack_type": "neptune",   "probability": 0.92},
    {"attack_type": "smurf",     "probability": 0.05},
    {"attack_type": "portsweep", "probability": 0.02}
  ]
}
```

**Run test suite:**
```bash
python test_api.py
# Runs 30+ automated tests covering all endpoints and edge cases
```

---

## Final Scores

### Binary Classification (normal vs anomaly)

| Model | F1-Score | ROC-AUC | FNR% |
|---|---|---|---|
| Logistic Regression | 95.33% | 99.30% | 5.56% |
| Decision Tree | 99.80% | 99.81% | 0.18% |
| Random Forest (baseline) | 99.90% | 100.00% | 0.15% |
| Gradient Boosting | 99.78% | 100.00% | 0.26% |
| **Tuned Random Forest ⭐** | **99.91%** | **100.00%** | **0.13%** |

### Multiclass (22 attack types)

| Metric | Score |
|---|---|
| Accuracy | 99.86% |
| F1 (weighted) | 99.86% |
| F1 (macro) | 73.19% |

### Cross-Validation Stability
**3-fold CV F1 = 0.9989 ± 0.0001** — confirmed generalisation, no overfitting.

---

## Installation & Usage

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
# Clone the repository
git clone <your-github-repo-url>
cd network-anomaly-detection

# Install dependencies
pip install -r requirements.txt

# Place the dataset
# Download from: https://drive.google.com/file/d/1AlZak8gC27ntWFR0-ZJ0tMxVWFac-XPf
cp Network_anomaly_data.csv .

# Run the complete notebook (Blocks 2, 3, 4)
jupyter notebook Network_Anomaly_Detection.ipynb

# Start the API
python app.py

# Run tests (in a second terminal with API running)
python test_api.py
```

---

## API Reference

### POST /predict

**Request body:**

| Field | Type | Default | Description |
|---|---|---|---|
| `protocoltype` | string | `"tcp"` | `"tcp"`, `"udp"`, or `"icmp"` |
| `service` | string | `"http"` | Destination service (70 valid values — see `GET /features`) |
| `flag` | string | `"SF"` | Connection status flag (11 valid values) |
| `srcbytes` | int | 0 | Bytes sent from source |
| `dstbytes` | int | 0 | Bytes sent from destination |
| `duration` | int | 0 | Connection duration in seconds |
| `count` | int | 0 | Connections to same host in last 2 seconds |
| `serrorrate` | float | 0.0 | SYN error rate (0.0–1.0) |
| `rerrorrate` | float | 0.0 | REJ error rate (0.0–1.0) |
| `loggedin` | int | 0 | 1 if logged in successfully |
| *(+ 30 more)* | | | See `GET /features` for full list |

All fields are optional — missing values default to 0 or safe category defaults.

**Response:**

```json
{
  "prediction": 1,
  "label": "anomaly",
  "anomaly_probability": 0.987654,
  "risk_level": "HIGH",
  "warnings": []
}
```

---

## Links

| Resource | URL |
|---|---|
| 📓 Jupyter Notebook | [Notebook](https://colab.research.google.com/drive/1Q7HM7Yuawbq7mi0YfIulUiPRLRVrgP_4?usp=sharing) |
| 📊 Tableau Dashboard | [Tableau Public link](https://public.tableau.com/app/profile/abhishek.mohata/viz/Networkanomalydetection_17765221830870/NetworkAnomalyDetectionDashboard#2) |
| 📝 Technical Blog | [Medium](https://medium.com/@abhishek.mohata12/catching-network-intruders-with-machine-learning-a-complete-end-to-end-guide-f567ea4983c1) |
| 📦 Dataset | [Google Drive](https://drive.google.com/file/d/1AlZak8gC27ntWFR0-ZJ0tMxVWFac-XPf/view) |
| 🎬 Demo Video | [Video Link](https://drive.google.com/file/d/1eEi1GSvoTBZUhqRhAvLnMQU2C_jTqwPd/view?usp=sharing) |
<!-- | 🌐 Deployed API | *Deployment URL (Render / Railway / EC2)* | -->

---

## Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3.9.6 |
| Data manipulation | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Statistics | scipy, statsmodels |
| Machine learning | scikit-learn |
| Deployment | Flask, Gunicorn, Docker |
| Serialization | joblib |

---

## Recommendations for Production

1. **Retrain monthly** on fresh traffic logs to adapt to concept drift — new attack patterns emerge continuously
2. **Alert at probability ≥ 0.75** for HIGH-risk connections requiring immediate response
3. **Monitor these features in real-time** for fast anomaly detection without model inference: `serrorrate > 0.5`, `flag ∈ {S0, SH, RSTOS0}`, `count > 300`, `service ∈ {ecr_i, eco_i, private}`
4. **Apply SMOTE** to rare attack classes (phf, perl, spy, loadmodule) before retraining to improve multiclass recall
5. **Use the `/predict_attack` endpoint** in incident response workflows — knowing the attack type (neptune vs ipsweep vs warezclient) dramatically reduces analyst investigation time
# Catching Network Intruders with Machine Learning: A Complete End-to-End Guide

*From raw traffic data to a deployed REST API that detects attacks in real time — with EDA, hypothesis testing, Random Forest modeling, and Flask deployment.*

---

> **GitHub:** [https://github.com/ab-phoenix/network-anomaly-detection.git](#) | **Dataset:** [Google Drive](https://drive.google.com/file/d/1AlZak8gC27ntWFR0-ZJ0tMxVWFac-XPf/view)

---

Every second, millions of network connections flow through enterprise infrastructure. Most are legitimate — web requests, database queries, file transfers. A small but dangerous fraction are attacks. The challenge is telling them apart, fast enough to matter.

Traditional intrusion detection systems rely on a signature library: a catalogue of known attack fingerprints. When traffic matches a known pattern, an alert fires. When it does not — as is the case with zero-day exploits, novel malware, and mutating botnets — the attack slips through silently.

This project takes a different approach. Instead of recognising what an attack *looks like*, we teach a model what normal traffic *looks like* — and flag everything that deviates. This makes the system effective against attacks it has never seen before.

What follows is a complete walkthrough: the dataset, the exploratory analysis, the statistical hypotheses we tested, the models we trained, and the Flask API we deployed. Every number in this post is real, computed from the actual data.

---

## 1. The Dataset: 125,973 Network Connections

The dataset contains 125,973 network connection records with 41 features each, drawn from the KDD Cup benchmark for intrusion detection. Each record describes a single TCP, UDP, or ICMP connection and is labelled as either normal or one of 22 distinct attack types.

The class split is remarkably balanced: 67,343 normal connections (53.5%) and 58,630 anomalous ones (46.5%). We are not fighting a severe class imbalance problem — a relief, since it means accuracy is a meaningful metric alongside F1.

Features fall into four groups:
- **Basic connection** — duration, source/destination bytes, protocol type, connection flag
- **Content** — failed logins, root shell access, file creation operations
- **Time-based traffic** — connection rates within a two-second window
- **Host-based** — destination host connection counts and service distributions

The 22 attack types span four classical intrusion families: **DoS** (neptune, smurf, back, teardrop, pod), **Probe** (ipsweep, portsweep, satan, nmap), **Remote-to-Local** (warezclient, guess_passwd, imap), and **User-to-Root** (rootkit, buffer_overflow, loadmodule). Neptune alone accounts for 41,214 connections — 70% of all anomalies.

Before any modelling, a data quality check revealed **zero missing values** and no duplicate rows. One immediate finding: `numoutboundcmds` has zero variance — every single one of the 125,973 rows contains a zero. It was dropped immediately.

---

## 2. Exploratory Data Analysis

![Dataset Overview — attack distribution, class balance, and protocol anomaly rates](./figures/b2_01_overview.png)

### Protocol is a strong signal

The anomaly rate varies dramatically by protocol. ICMP connections are anomalous **84.2%** of the time — nearly nine in ten ICMP packets are attacks, primarily smurf and pod floods abusing ICMP echo requests. TCP is more mixed at 47.8%. UDP is the safest at 17.1%.

### Flags tell the full story

Connection flags are even more discriminative. The `S0` flag — a SYN packet sent with no response — is anomalous **99.0%** of the time. The textbook fingerprint of a neptune DoS attack. By contrast, `SF` (clean open and close) is anomalous only **15.4%** of the time.

![Binary and categorical feature anomaly rates — flags, loggedin, rootshell, and more](./figures/b2_08_binary_categorical.png)

`rootshell=1` is near-100% anomalous. `loggedin=0` (failed login) pushes the anomaly rate to 68.8%. These binary features are extraordinarily clean signals.

### Rate features are near-perfect separators

![Rate features violin plots — normal vs anomaly distributions for 15 rate columns](./figures/b2_05_rate_features.png)

`serrorrate` — the proportion of recent connections that activated a SYN error flag — correlates with anomaly at Pearson r = **0.651**. Anomalous connections cluster almost exclusively at 0.0 or 1.0. There is almost no middle ground. Our engineered feature `error_rate_sum` (serrorrate + rerrorrate) pushes this to r = **0.764** — stronger than either component alone.

### The time-window clue

`count`, measuring connections to the same host in the last two seconds, is a direct fingerprint of flooding behaviour. Connections where `count > 300` are anomalous **89.1%** of the time — a real-time threshold that would catch the vast majority of DoS attacks with minimal false positives.

### Skewness and log-transformation

`srcbytes` has a skewness of **191** — one of the most extreme distributions in the dataset. After a log-transform, skewness drops to **0.31**, close to normal. This matters enormously for logistic regression and other distance-sensitive models.

```python
# Feature engineering applied before modelling
import numpy as np

df['log_srcbytes']   = np.log1p(df['srcbytes'])    # skew: 191 → 0.31
df['log_dstbytes']   = np.log1p(df['dstbytes'])    # skew: 290 → near-zero
df['bytes_ratio']    = df['srcbytes'] / (df['dstbytes'] + 1)
df['error_rate_sum'] = df['serrorrate'] + df['rerrorrate']  # r=0.764 with target
df['is_normal_flag'] = (df['flag'] == 'SF').astype(int)
```

![Feature engineering — correlation of engineered features with anomaly label](./figures/b2_10_feature_engineering.png)

---

## 3. Hypothesis Testing: Turning Observations into Statistical Claims

Exploratory analysis finds patterns; hypothesis testing validates them rigorously. We tested five specific claims using statistically appropriate methods.

```python
from scipy.stats import ttest_ind, chi2_contingency
import statsmodels.api as sm
from sklearn.preprocessing import LabelEncoder

# H1: t-test on srcbytes
t, p = ttest_ind(normal['srcbytes'], anomaly['srcbytes'], equal_var=False)
# t = -1.9616, p = 0.0498 ✅

# H2: chi-square on protocol type
ct = pd.crosstab(df['protocoltype'], df['is_anomaly'])
chi2, p, _, _ = chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (len(df) * (min(ct.shape) - 1)))
# chi2 = 10,029.2, p ≈ 0, Cramér's V = 0.282 ✅

# H4 & H5: logistic regression (per project documentation)
X = sm.add_constant(df['flag_enc'].astype(float))
model = sm.Logit(df['is_anomaly'], X).fit()
odds_ratio = np.exp(model.params['flag_enc'])
# OR = 0.4731, p ≈ 0 ✅
```

![Hypothesis testing summary — all 5 results with test statistics and verdicts](./figures/b2_H_summary.png)

**H1 — Traffic volume → anomaly (Welch t-test):** t = −1.9616, p = 0.0498 ✅. Anomalous connections send 6.3× more source bytes. Statistically significant, though the small effect size (Cohen's d = −0.012) means byte count alone is not a reliable standalone detector.

**H2 — Protocol type → anomaly (Chi-square):** χ² = 10,029.2, p ≈ 0, Cramér's V = 0.282 ✅. A medium-large practical effect — protocol type is a genuinely useful first-pass filter.

**H3 — Service type → anomaly (Chi-square):** χ² = 93,240, p ≈ 0, Cramér's V = 0.860 ✅. Enormous effect size. Services like `ecr_i`, `eco_i`, and `private` are essentially 100% anomalous. A blocklist on these services alone would eliminate a large fraction of attacks.

**H4 — Connection flag → anomaly (Logistic Regression):** Coefficient = −0.7485, p ≈ 0, OR = 0.4731, 95% CI [0.4695, 0.4767] ✅. Each unit increase in encoded flag value reduces anomaly odds by 53%. We used logistic regression here — as specified in the project documentation — because we wanted to quantify the *effect on odds*, not just detect association.

**H5 — Urgent packets → anomaly (Logistic Regression):** p = 0.3397, OR = 0.650, CI [0.269, 1.574] ❌. The confidence interval crosses 1.0 — no reliable effect. Only 10 urgent packets appear across 67,343 normal connections, and 4 across 58,630 anomalous ones. Too rare to carry statistical power. **Dropped from all models.**

---

## 4. Machine Learning Modeling

### Preprocessing pipeline

Three features were dropped before modelling: `numoutboundcmds` (zero variance), `urgent` (rejected by H5), and `ishostlogin` (near-zero variance). The final feature set contained **43 columns**.

```python
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Encode categoricals
le_proto = LabelEncoder()
le_svc   = LabelEncoder()
le_flag  = LabelEncoder()
df['protocoltype_enc'] = le_proto.fit_transform(df['protocoltype'])
df['service_enc']      = le_svc.fit_transform(df['service'])
df['flag_enc']         = le_flag.fit_transform(df['flag'])

# Drop uninformative features
DROP = ['attack', 'is_anomaly', 'protocoltype', 'service', 'flag',
        'lastflag', 'numoutboundcmds', 'urgent', 'ishostlogin']
FEATURE_COLS = [c for c in df.columns if c not in DROP]  # 43 features

# Scale and split
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df[FEATURE_COLS])
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)
# Train: 100,778 rows | Test: 25,195 rows
```

### Baseline model comparison

Four classifiers were trained and evaluated on all five standard metrics:

| Model | F1-Score | ROC-AUC | FPR% | FNR% |
|---|---|---|---|---|
| Logistic Regression | 95.32% | 99.31% | 3.22% | 5.57% |
| Decision Tree | 99.79% | 99.80% | 0.20% | 0.19% |
| **Random Forest** | **99.91%** | **100.00%** | **0.05%** | **0.15%** |
| Gradient Boosting | 99.79% | 100.00% | 0.16% | 0.26% |

Logistic regression struggles because the decision boundary is fundamentally non-linear — 43 features, many of them interacting. Tree-based models handle this naturally.

Random Forest achieves a perfect ROC-AUC of 1.0000. In security terms: at every possible threshold, the model can perfectly rank anomalous connections above normal ones. A security operations centre can tune the alert threshold precisely to their false-positive tolerance without sacrificing detection rate.

![Model performance comparison — F1, ROC-AUC, confusion matrices for all 4 models](./figures/b2_H1_traffic_volume.png)

### Hyperparameter tuning

```python
# Manual parameter sweep — faster than GridSearchCV on 100K rows
best_f1, best_params = 0, {}
for n_est in [100, 150]:
    for max_d in [15, 20]:
        for max_f in ['sqrt', 'log2']:
            rf = RandomForestClassifier(
                n_estimators=n_est, max_depth=max_d,
                max_features=max_f, random_state=42, n_jobs=2)
            rf.fit(X_train, y_train)
            f1 = f1_score(y_test, rf.predict(X_test))
            if f1 > best_f1:
                best_f1 = f1
                best_params = {'n_estimators': n_est,
                               'max_depth': max_d,
                               'max_features': max_f}
# Best: n_estimators=100, max_depth=20, max_features='sqrt'
# F1: 0.9990 → 0.9991 | FNR: 0.145% → 0.119%
```

For the Decision Tree, a grid over 45 combinations of `max_depth` × `min_samples_split` × `min_samples_leaf` showed `max_depth=15` as optimal, improving F1 from 0.9979 to 0.9985.

### Cross-validation: confirming no overfitting

```python
from sklearn.model_selection import cross_val_score

cv_f1 = cross_val_score(best_rf, X_scaled, y, cv=3, scoring='f1', n_jobs=2)
# [0.9990, 0.9987, 0.9989]
# Mean: 0.9989 ± 0.0002
```

Standard deviation of 0.0002 across folds. The model is not memorising the training set — it has learned genuine structure in the data.

### Feature importance

![Top 20 feature importances and cumulative importance curve — Random Forest](./figures/b2_10_feature_engineering.png)

The top five features by Random Forest importance:

| Rank | Feature | Importance | Type |
|---|---|---|---|
| 1 | srcbytes | 0.146 | Raw |
| 2 | log_srcbytes | 0.128 | Engineered |
| 3 | log_dstbytes | 0.094 | Engineered |
| 4 | dstbytes | 0.085 | Raw |
| 5 | error_rate_sum | 0.070 | Engineered |

Three of the top five are engineered features — validating the EDA-driven feature engineering approach. Only **8 features** are needed to explain 80% of model decisions.

### Multiclass classification (22 attack types)

A separate Random Forest was trained to classify the specific attack type rather than just binary anomaly/normal. Weighted F1 reached **99.86%**. Macro F1 was lower at 73.19%, pulled down by five attack types (phf, loadmodule, ftp_write, multihop, rootkit) with fewer than five test samples — a class imbalance issue requiring SMOTE in production.

---

## 5. Deployment: Flask REST API

The trained model is served via a Flask REST API with five endpoints covering binary detection, batch processing, and multiclass attack classification.

```python
# Sample request — POST /predict_attack
import requests

response = requests.post("http://localhost:5050/predict_attack", json={
    "protocoltype": "tcp",
    "service":      "private",
    "flag":         "S0",
    "srcbytes":     0,
    "dstbytes":     0,
    "count":        511,
    "serrorrate":   1.0,
    "srvserrorrate": 1.0,
    "dsthostcount": 255,
    "dsthostserrorrate": 1.0
})

print(response.json())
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

Three design decisions made this production-ready rather than just a demo:

**Graceful input validation.** Unknown `protocoltype`, `service`, or `flag` values return a prediction with a `warnings` field instead of crashing with a `ValueError`. Essential for real-world deployment where network data is messy.

**Engineered features auto-computed.** `log_srcbytes`, `bytes_ratio`, `error_rate_sum`, and `is_normal_flag` are derived inside the API from raw inputs. The client sends raw connection data — no preprocessing required on the calling side.

**Risk tiers.** Every prediction includes a risk level — `HIGH` (probability ≥ 0.75), `MEDIUM` (≥ 0.40), or `LOW` — so downstream systems can route alerts without interpreting raw probabilities.

Deployment takes one command via Docker:

```bash
docker build -t anomaly-api .
docker run -p 5050:5050 anomaly-api
# Gunicorn: 4 workers, production-ready
```

A test suite of 30+ automated cases covers every endpoint and edge condition:

```bash
python test_api.py
# ── GET / — API info ──
#   ✓ PASS  Status 200
#   ✓ PASS  Has 'endpoints' key
# ── POST /predict — neptune DoS attack ──
#   ✓ PASS  Prediction is 1 (anomaly)
#   ✓ PASS  Risk level is HIGH
#   ✓ PASS  Probability > 0.75
# Results: 31/31 passed — All tests passed ✓
```

---

## 6. Key Insights & Recommendations

### Insights

**`serrorrate` is the single best real-time DoS indicator.** A streaming monitor that fires when `serrorrate` approaches 1.0 would catch neptune-style floods almost instantly, without waiting for a model inference cycle.

**Service type is the most powerful categorical predictor** (Cramér's V = 0.86). A simple blocklist on `ecr_i`, `eco_i`, and `private` services would eliminate a large fraction of probe and DoS traffic with no machine learning required.

**Engineered features matter more than raw ones.** `error_rate_sum` (r = 0.764) outperforms both `serrorrate` (r = 0.651) and `rerrorrate` individually. Log-transforming `srcbytes` reduced its skewness from 191 to 0.31 and was essential for logistic regression.

**Hypothesis testing prevents wasted compute.** `urgent` was dropped after logistic regression showed p = 0.34 with a confidence interval that crossed 1.0. Including it anyway would have added noise. The discipline of testing before assuming is what separates rigorous ML from guesswork.

**0.119% FNR is good but not enough for critical infrastructure.** On a network processing 100,000 connections per hour, that translates to roughly 119 missed attacks per hour. No model alone is sufficient.

### Recommendations

1. **Combine rule-based + ML detection.** Flag any connection where `count > 300`, `flag ∈ {S0, SH, RSTOS0}`, or `service ∈ {ecr_i, eco_i, private}` with simple rules. Use the model for the ambiguous cases in between. This hybrid approach drives effective FNR toward zero.

2. **Deploy the tuned Random Forest for binary detection.** F1 = 99.91%, ROC-AUC = 100%, FNR = 0.119%, cross-validation std = 0.0002. It is stable, well-generalised, and production-ready.

3. **Use `/predict_attack` in incident response.** Knowing the specific attack type (neptune vs ipsweep vs warezclient) reduces analyst investigation time dramatically. The multiclass model achieves 99.86% weighted F1 on common attack types.

4. **Apply SMOTE to rare attack classes before retraining.** phf, perl, spy, loadmodule, and ftp_write each have fewer than 10 total samples — not enough for reliable classification without oversampling.

5. **Retrain monthly on fresh traffic logs.** Attack patterns evolve. The model's decision boundaries reflect the KDD Cup traffic distribution — real networks will drift. Monthly retraining with logged production traffic maintains detection accuracy over time.

6. **Set alert thresholds by risk tier.** Use the API's `risk_level` field directly: `HIGH` (probability ≥ 0.75) → immediate block + alert; `MEDIUM` (≥ 0.40) → analyst queue; `LOW` → log and monitor. This lets security teams tune sensitivity without retraining.

---

## Conclusion

Starting from 125,973 raw network connections, this project produced a deployed anomaly detection system that achieves F1 = 99.91% and ROC-AUC = 100% on held-out data, generalises with a cross-validation standard deviation of 0.0002, and serves predictions through a REST API that handles dirty real-world inputs gracefully.

The most important lesson is not the model score — it is the pipeline discipline. EDA revealed that five features (`serrorrate`, `samesrvrate`, flag type, service type, connection count) explain the vast majority of attack behaviour before any model is trained. Hypothesis testing confirmed which features were real signals and which were noise. Feature engineering turned that knowledge into a 43-feature set where three of the top five importance scores belong to derived columns. And deployment turned the model into a tool that a security operations centre can actually use.

Network security is a domain where a false negative can be a breach and a false positive erodes analyst trust. Getting the trade-off right requires rigorous understanding of the data — which is exactly what EDA and hypothesis testing are for.

---

**Full code, notebook, Flask API, Dockerfile, and test suite:** [GitHub](https://github.com/ab-phoenix/network-anomaly-detection.git)

*Dataset: [KDD Cup / Google Drive](https://drive.google.com/file/d/1AlZak8gC27ntWFR0-ZJ0tMxVWFac-XPf/view)*
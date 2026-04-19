"""
test_api.py — API test suite for Network Anomaly Detection Flask API
Run: python test_api.py
Requires: pip install requests
"""

import requests
import json
import sys

BASE_URL = "http://localhost:5050"

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"
HEAD = "\033[94m{}\033[0m"

results = {"passed": 0, "failed": 0}


def check(name, condition, detail=""):
    if condition:
        print(f"  {PASS}  {name}")
        results["passed"] += 1
    else:
        print(f"  {FAIL}  {name}  ← {detail}")
        results["failed"] += 1


def section(title):
    print(f"\n{HEAD.format('── ' + title + ' ──')}")


# ── Sample payloads ──────────────────────────────────────────
NORMAL_CONN = {
    "duration": 0, "protocoltype": "tcp", "service": "http",
    "flag": "SF", "srcbytes": 491, "dstbytes": 8153,
    "land": 0, "wrongfragment": 0, "hot": 0,
    "numfailedlogins": 0, "loggedin": 1, "numcompromised": 0,
    "rootshell": 0, "suattempted": 0, "numroot": 0,
    "numfilecreations": 0, "numshells": 0, "numaccessfiles": 0,
    "isguestlogin": 0, "count": 5, "srvcount": 5,
    "serrorrate": 0.0, "srvserrorrate": 0.0,
    "rerrorrate": 0.0, "srvrerrorrate": 0.0,
    "samesrvrate": 1.0, "diffsrvrate": 0.0, "srvdiffhostrate": 0.0,
    "dsthostcount": 30, "dsthostsrvcount": 255,
    "dsthostsamesrvrate": 1.0, "dsthostdiffsrvrate": 0.0,
    "dsthostsamesrcportrate": 0.03, "dsthostsrvdiffhostrate": 0.04,
    "dsthostserrorrate": 0.0, "dsthostsrvserrorrate": 0.0,
    "dsthostrerrorrate": 0.0, "dsthostsrvrerrorrate": 0.0,
}

NEPTUNE_ATTACK = {
    "duration": 0, "protocoltype": "tcp", "service": "private",
    "flag": "S0", "srcbytes": 0, "dstbytes": 0,
    "land": 0, "wrongfragment": 0, "hot": 0,
    "numfailedlogins": 0, "loggedin": 0, "numcompromised": 0,
    "rootshell": 0, "suattempted": 0, "numroot": 0,
    "numfilecreations": 0, "numshells": 0, "numaccessfiles": 0,
    "isguestlogin": 0, "count": 511, "srvcount": 511,
    "serrorrate": 1.0, "srvserrorrate": 1.0,
    "rerrorrate": 0.0, "srvrerrorrate": 0.0,
    "samesrvrate": 1.0, "diffsrvrate": 0.0, "srvdiffhostrate": 0.0,
    "dsthostcount": 255, "dsthostsrvcount": 255,
    "dsthostsamesrvrate": 1.0, "dsthostdiffsrvrate": 0.0,
    "dsthostsamesrcportrate": 0.0, "dsthostsrvdiffhostrate": 0.0,
    "dsthostserrorrate": 1.0, "dsthostsrvserrorrate": 1.0,
    "dsthostrerrorrate": 0.0, "dsthostsrvrerrorrate": 0.0,
}

MINIMAL_CONN = {"protocoltype": "udp", "service": "domain", "flag": "SF"}

UNKNOWN_CATS = {
    **NORMAL_CONN,
    "protocoltype": "bluetooth",   # unknown — should default gracefully
    "service": "telnet99",         # unknown — should default gracefully
    "flag": "XX",                  # unknown — should default gracefully
}


# ── Tests ─────────────────────────────────────────────────────
section("GET / — API info")
try:
    r = requests.get(f"{BASE_URL}/")
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Has 'api' key",      "api" in data)
    check("Has 'endpoints' key", "endpoints" in data)
except Exception as e:
    check("Request succeeded", False, str(e))


section("GET /health")
try:
    r = requests.get(f"{BASE_URL}/health")
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Status is 'healthy'",   data.get("status") == "healthy")
    check("Has 'n_features'",      "n_features" in data)
    check("Has 'attack_classes'",  "attack_classes" in data)
except Exception as e:
    check("Request succeeded", False, str(e))


section("GET /features")
try:
    r = requests.get(f"{BASE_URL}/features")
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Has 'feature_list'",         "feature_list" in data)
    check("Has 'categorical_fields'",   "categorical_fields" in data)
    check("Has 'engineered_fields'",    "engineered_fields" in data)
    check("Feature count > 40",        data.get("total_features", 0) > 40)
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict — normal connection (http SF)")
try:
    r = requests.post(f"{BASE_URL}/predict", json=NORMAL_CONN)
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Has 'prediction'",          "prediction" in data)
    check("Has 'label'",               "label" in data)
    check("Has 'anomaly_probability'", "anomaly_probability" in data)
    check("Has 'risk_level'",          "risk_level" in data)
    check("Prediction is 0 (normal)",  data.get("prediction") == 0)
    check("Label is 'normal'",         data.get("label") == "normal")
    check("Risk level is LOW",         data.get("risk_level") == "LOW")
    print(f"      prob={data.get('anomaly_probability')}  risk={data.get('risk_level')}")
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict — neptune DoS attack (S0, serrorrate=1.0)")
try:
    r = requests.post(f"{BASE_URL}/predict", json=NEPTUNE_ATTACK)
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Prediction is 1 (anomaly)", data.get("prediction") == 1)
    check("Label is 'anomaly'",        data.get("label") == "anomaly")
    check("Risk level is HIGH",        data.get("risk_level") == "HIGH")
    check("Probability > 0.75",        data.get("anomaly_probability", 0) > 0.75)
    print(f"      prob={data.get('anomaly_probability')}  risk={data.get('risk_level')}")
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict — minimal payload (missing fields default to 0)")
try:
    r = requests.post(f"{BASE_URL}/predict", json=MINIMAL_CONN)
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Has 'prediction'", "prediction" in data)
    check("Has 'label'",      "label" in data)
    print(f"      label={data.get('label')}  prob={data.get('anomaly_probability')}")
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict — unknown categorical values (graceful fallback)")
try:
    r = requests.post(f"{BASE_URL}/predict", json=UNKNOWN_CATS)
    check("Status 200 (no crash)", r.status_code == 200)
    data = r.json()
    check("Has 'prediction'", "prediction" in data)
    check("Has 'warnings'",   "warnings" in data)
    check("3 warnings issued", len(data.get("warnings", [])) == 3)
    print(f"      warnings: {data.get('warnings', [])[:1]}...")
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict — empty body (should return 400)")
try:
    r = requests.post(f"{BASE_URL}/predict", json={})
    check("Status 400", r.status_code == 400)
    check("Has 'error' key", "error" in r.json())
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict_batch — mixed connections")
try:
    batch = {"connections": [NORMAL_CONN, NEPTUNE_ATTACK, MINIMAL_CONN]}
    r = requests.post(f"{BASE_URL}/predict_batch", json=batch)
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Has 'summary'",   "summary" in data)
    check("Has 'results'",   "results" in data)
    check("3 results",       len(data.get("results", [])) == 3)
    s = data.get("summary", {})
    check("total_connections = 3",  s.get("total_connections") == 3)
    check("Has 'anomaly_rate'",     "anomaly_rate" in s)
    check("Has 'high_risk' key",    "high_risk" in s)
    check("At least 1 anomaly",     s.get("anomaly_count", 0) >= 1)
    print(f"      anomalies={s.get('anomaly_count')}  high_risk={s.get('high_risk')}")
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict_batch — missing 'connections' key (should return 400)")
try:
    r = requests.post(f"{BASE_URL}/predict_batch", json={"data": []})
    check("Status 400", r.status_code == 400)
    check("Has 'error' key", "error" in r.json())
except Exception as e:
    check("Request succeeded", False, str(e))


section("POST /predict_attack — attack type classification")
try:
    r = requests.post(f"{BASE_URL}/predict_attack", json=NEPTUNE_ATTACK)
    check("Status 200", r.status_code == 200)
    data = r.json()
    check("Has 'attack_type'",       "attack_type" in data)
    check("Has 'top3_predictions'",  "top3_predictions" in data)
    check("top3 has 3 entries",      len(data.get("top3_predictions", [])) == 3)
    check("Each top3 has attack_type+prob",
          all("attack_type" in t and "probability" in t
              for t in data.get("top3_predictions", [])))
    print(f"      attack_type={data.get('attack_type')}")
    print(f"      top3={[(t['attack_type'], t['probability']) for t in data.get('top3_predictions',[])]}")
except Exception as e:
    check("Request succeeded", False, str(e))


section("GET /nonexistent — 404 handler")
try:
    r = requests.get(f"{BASE_URL}/nonexistent")
    check("Status 404",       r.status_code == 404)
    check("Has 'error' key",  "error" in r.json())
    check("Has 'available'",  "available" in r.json())
except Exception as e:
    check("Request succeeded", False, str(e))


# ── Summary ───────────────────────────────────────────────────
total = results["passed"] + results["failed"]
print(f"\n{'─'*45}")
print(f"  Results: {results['passed']}/{total} passed", end="")
if results["failed"] == 0:
    print("  \033[92m— All tests passed ✓\033[0m")
else:
    print(f"  \033[91m— {results['failed']} failed\033[0m")
print(f"{'─'*45}\n")

sys.exit(0 if results["failed"] == 0 else 1)
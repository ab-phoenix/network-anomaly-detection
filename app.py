"""
Network Anomaly Detection — Flask REST API
==========================================
Model  : Tuned Random Forest (F1=0.9991, ROC-AUC=1.0000)
Author : Network Security ML Project
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os
import logging
from datetime import datetime

# ── App setup ───────────────────────────────────────────────
app = Flask(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Load artifacts ──────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

try:
    model        = joblib.load(os.path.join(ARTIFACT_DIR, "rf_model.pkl"))
    scaler       = joblib.load(os.path.join(ARTIFACT_DIR, "scaler.pkl"))
    le_proto     = joblib.load(os.path.join(ARTIFACT_DIR, "le_proto.pkl"))
    le_svc       = joblib.load(os.path.join(ARTIFACT_DIR, "le_svc.pkl"))
    le_flag      = joblib.load(os.path.join(ARTIFACT_DIR, "le_flag.pkl"))
    feature_cols = joblib.load(os.path.join(ARTIFACT_DIR, "feature_cols.pkl"))
    model_mc     = joblib.load(os.path.join(ARTIFACT_DIR, "rf_multiclass.pkl"))
    le_attack    = joblib.load(os.path.join(ARTIFACT_DIR, "le_attack.pkl"))
    logger.info(f"All artifacts loaded — {len(feature_cols)} features")
except Exception as e:
    logger.error(f"Failed to load artifacts: {e}")
    raise

# ── Known valid categories (for input validation) ───────────
VALID_PROTOCOLS = set(le_proto.classes_)
VALID_SERVICES  = set(le_svc.classes_)
VALID_FLAGS     = set(le_flag.classes_)


# ── Preprocessing ────────────────────────────────────────────
def preprocess(data: dict) -> tuple[np.ndarray, list[str]]:
    """
    Encode categoricals, compute engineered features, scale.
    Returns (X_scaled, warnings_list).
    Handles unknown categories gracefully instead of crashing.
    """
    warnings = []
    row = {col: 0 for col in feature_cols}   # default all to 0

    # ── Copy numeric fields ──────────────────────────────────
    numeric_fields = [
        "duration", "srcbytes", "dstbytes", "land", "wrongfragment",
        "hot", "numfailedlogins", "loggedin", "numcompromised",
        "rootshell", "suattempted", "numroot", "numfilecreations",
        "numshells", "numaccessfiles", "isguestlogin", "count",
        "srvcount", "serrorrate", "srvserrorrate", "rerrorrate",
        "srvrerrorrate", "samesrvrate", "diffsrvrate", "srvdiffhostrate",
        "dsthostcount", "dsthostsrvcount", "dsthostsamesrvrate",
        "dsthostdiffsrvrate", "dsthostsamesrcportrate",
        "dsthostsrvdiffhostrate", "dsthostserrorrate",
        "dsthostsrvserrorrate", "dsthostrerrorrate", "dsthostsrvrerrorrate",
    ]
    for field in numeric_fields:
        if field in data:
            try:
                row[field] = float(data[field])
            except (TypeError, ValueError):
                warnings.append(f"Invalid value for '{field}', defaulting to 0")

    # ── Encode protocoltype ──────────────────────────────────
    proto = str(data.get("protocoltype", "tcp")).lower()
    if proto in VALID_PROTOCOLS:
        row["protocoltype_enc"] = int(le_proto.transform([proto])[0])
    else:
        row["protocoltype_enc"] = int(le_proto.transform(["tcp"])[0])
        warnings.append(
            f"Unknown protocoltype '{proto}', defaulted to 'tcp'. "
            f"Valid: {sorted(VALID_PROTOCOLS)}"
        )

    # ── Encode service ───────────────────────────────────────
    svc = str(data.get("service", "http")).lower()
    if svc in VALID_SERVICES:
        row["service_enc"] = int(le_svc.transform([svc])[0])
    else:
        row["service_enc"] = int(le_svc.transform(["http"])[0])
        warnings.append(
            f"Unknown service '{svc}', defaulted to 'http'. "
            f"Valid values available at GET /features"
        )

    # ── Encode flag ──────────────────────────────────────────
    flag = str(data.get("flag", "SF")).upper()
    if flag in VALID_FLAGS:
        row["flag_enc"] = int(le_flag.transform([flag])[0])
    else:
        row["flag_enc"] = int(le_flag.transform(["SF"])[0])
        warnings.append(
            f"Unknown flag '{flag}', defaulted to 'SF'. "
            f"Valid: {sorted(VALID_FLAGS)}"
        )

    # ── Engineered features (must match Block 3 pipeline) ────
    src  = max(0, row["srcbytes"])
    dst  = max(0, row["dstbytes"])
    serr = row["serrorrate"]
    rerr = row["rerrorrate"]
    flg  = flag

    row["log_srcbytes"]   = float(np.log1p(src))
    row["log_dstbytes"]   = float(np.log1p(dst))
    row["bytes_ratio"]    = float(src / (dst + 1))
    row["error_rate_sum"] = float(serr + rerr)
    row["is_normal_flag"] = 1 if flg == "SF" else 0

    # ── Build DataFrame in exact feature order, scale ────────
    df_row  = pd.DataFrame([row])[feature_cols]
    X_scaled = scaler.transform(df_row)
    return X_scaled, warnings


def risk_level(prob: float) -> str:
    if prob >= 0.75:
        return "HIGH"
    elif prob >= 0.40:
        return "MEDIUM"
    return "LOW"


# ── Routes ───────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "api":     "Network Anomaly Detection API",
        "version": "2.0",
        "model":   "Random Forest (F1=0.9991, ROC-AUC=1.0000)",
        "endpoints": {
            "GET  /":               "API info",
            "GET  /health":         "Health check + model info",
            "GET  /features":       "Expected input features & valid categories",
            "POST /predict":        "Predict single connection",
            "POST /predict_batch":  "Predict multiple connections",
            "POST /predict_attack": "Predict specific attack type (multiclass)",
        }
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":        "healthy",
        "timestamp":     datetime.utcnow().isoformat() + "Z",
        "model":         "RandomForestClassifier",
        "n_features":    len(feature_cols),
        "attack_classes": int(len(le_attack.classes_)),
    })


@app.route("/features", methods=["GET"])
def features():
    return jsonify({
        "total_features": len(feature_cols),
        "feature_list":   feature_cols,
        "categorical_fields": {
            "protocoltype": sorted(list(VALID_PROTOCOLS)),
            "service":      sorted(list(VALID_SERVICES)),
            "flag":         sorted(list(VALID_FLAGS)),
        },
        "engineered_fields": [
            "log_srcbytes", "log_dstbytes", "bytes_ratio",
            "error_rate_sum", "is_normal_flag"
        ],
        "note": (
            "Engineered fields are computed automatically from raw inputs. "
            "All numeric fields default to 0 if not provided. "
            "Unknown categorical values are replaced with safe defaults."
        )
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict whether a single network connection is anomalous.

    Request body (JSON):
    {
        "duration": 0,
        "protocoltype": "tcp",
        "service": "http",
        "flag": "SF",
        "srcbytes": 491,
        "dstbytes": 0,
        "count": 2,
        "serrorrate": 0.0,
        ...
    }

    Response:
    {
        "prediction": 0,
        "label": "normal",
        "anomaly_probability": 0.02,
        "risk_level": "LOW",
        "warnings": []
    }
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "Empty or invalid JSON body"}), 400

        X, warnings = preprocess(data)

        prediction  = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])

        response = {
            "prediction":         prediction,
            "label":              "anomaly" if prediction == 1 else "normal",
            "anomaly_probability": round(probability, 6),
            "risk_level":         risk_level(probability),
        }
        if warnings:
            response["warnings"] = warnings

        logger.info(
            f"predict → label={response['label']} "
            f"prob={probability:.4f} risk={response['risk_level']}"
        )
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"predict error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Predict anomalies for a batch of connections.

    Request body (JSON):
    {
        "connections": [ { ... }, { ... } ]
    }

    Response includes per-connection results + aggregate summary.
    """
    try:
        body = request.get_json(force=True)
        if not body or "connections" not in body:
            return jsonify({"error": "Body must contain 'connections' list"}), 400

        connections = body["connections"]
        if not isinstance(connections, list) or len(connections) == 0:
            return jsonify({"error": "'connections' must be a non-empty list"}), 400

        if len(connections) > 1000:
            return jsonify({"error": "Batch size cannot exceed 1000 connections"}), 400

        results = []
        all_warnings = []

        for i, conn in enumerate(connections):
            X, warns = preprocess(conn)
            pred  = int(model.predict(X)[0])
            prob  = float(model.predict_proba(X)[0][1])
            entry = {
                "index":               i,
                "prediction":          pred,
                "label":               "anomaly" if pred == 1 else "normal",
                "anomaly_probability": round(prob, 6),
                "risk_level":          risk_level(prob),
            }
            if warns:
                entry["warnings"] = warns
                all_warnings.extend(warns)
            results.append(entry)

        anomaly_count = sum(1 for r in results if r["prediction"] == 1)
        high_risk     = sum(1 for r in results if r["risk_level"] == "HIGH")
        medium_risk   = sum(1 for r in results if r["risk_level"] == "MEDIUM")

        logger.info(
            f"predict_batch → {len(connections)} connections, "
            f"{anomaly_count} anomalies, {high_risk} HIGH risk"
        )

        return jsonify({
            "summary": {
                "total_connections": len(results),
                "anomaly_count":     anomaly_count,
                "normal_count":      len(results) - anomaly_count,
                "anomaly_rate":      round(anomaly_count / len(results), 4),
                "high_risk":         high_risk,
                "medium_risk":       medium_risk,
                "low_risk":          len(results) - high_risk - medium_risk,
            },
            "results": results,
        }), 200

    except Exception as e:
        logger.error(f"predict_batch error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/predict_attack", methods=["POST"])
def predict_attack():
    """
    Predict the specific attack type (22-class classification).
    Also returns binary anomaly result alongside.

    Same request format as /predict.
    Response includes 'attack_type' field.
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "Empty or invalid JSON body"}), 400

        X, warnings = preprocess(data)

        # Binary prediction
        bin_pred = int(model.predict(X)[0])
        bin_prob = float(model.predict_proba(X)[0][1])

        # Multiclass prediction
        mc_pred   = int(model_mc.predict(X)[0])
        mc_probs  = model_mc.predict_proba(X)[0]
        mc_label  = le_attack.classes_[mc_pred]

        # Top 3 predicted attack types with probabilities
        top3_idx  = mc_probs.argsort()[::-1][:3]
        top3      = [
            {
                "attack_type": le_attack.classes_[i],
                "probability": round(float(mc_probs[i]), 4)
            }
            for i in top3_idx
        ]

        response = {
            "prediction":          bin_pred,
            "label":               "anomaly" if bin_pred == 1 else "normal",
            "anomaly_probability": round(bin_prob, 6),
            "risk_level":          risk_level(bin_prob),
            "attack_type":         mc_label,
            "top3_predictions":    top3,
        }
        if warnings:
            response["warnings"] = warnings

        logger.info(
            f"predict_attack → {mc_label} "
            f"(binary={response['label']}, risk={response['risk_level']})"
        )
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"predict_attack error: {e}")
        return jsonify({"error": str(e)}), 500


# ── Error handlers ────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found", "available": [
        "GET /", "GET /health", "GET /features",
        "POST /predict", "POST /predict_batch", "POST /predict_attack"
    ]}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5050)
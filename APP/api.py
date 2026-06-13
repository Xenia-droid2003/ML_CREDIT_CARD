import os
import sys
import json
import time
import logging
from flask import Flask, request, jsonify
import joblib
import numpy as np
import datetime

# Настройка логирования 
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_entry = {
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "logger": record.name,
            "level": record.levelname,
            "message": record.getMessage()
        }
        return json.dumps(log_entry)

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger("ml-service")
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)

# ---------- Загрузка модели ----------
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pkl")
FEATURE_NAMES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

try:
    model = joblib.load(MODEL_PATH)
    logger.info('{"event": "model_loaded", "path": "%s"}', MODEL_PATH)
except Exception as e:
    logger.error('{"event": "model_load_failed", "error": "%s"}', str(e))
    sys.exit(1)

app = Flask(__name__)

# ---------- Эндпоинты ----------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    start_time = time.time()
    data = request.get_json()
    if not data:
        logger.warning('{"event": "no_json"}')
        return jsonify({"error": "Invalid JSON"}), 400

    # Игнорируем ID, если он есть
    data.pop("ID", None)

    # Проверка признаков
    missing = [f for f in FEATURE_NAMES if f not in data]
    if missing:
        msg = f"Missing features: {missing}"
        logger.warning('{"event": "missing_features", "error": "%s"}', msg)
        return jsonify({"error": msg}), 400

    try:
        features = np.array([[data[name] for name in FEATURE_NAMES]], dtype=float)
    except Exception as e:
        msg = f"Feature extraction error: {str(e)}"
        logger.warning('{"event": "invalid_features", "error": "%s"}', msg)
        return jsonify({"error": msg}), 400

    # Предсказание
    proba = model.predict_proba(features)[0, 1]
    pred = int(proba >= 0.5)

    response = {
        "default": pred,
        "probability": round(float(proba), 4)
    }

    elapsed = (time.time() - start_time) * 1000
    log_data = {
        "endpoint": "/predict",
        "status": 200,
        "response_time_ms": round(elapsed, 2),
        "prediction": pred,
        "probability": round(proba, 4)
    }
    logger.info(json.dumps(log_data))
    return jsonify(response)

# Точка входа 
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
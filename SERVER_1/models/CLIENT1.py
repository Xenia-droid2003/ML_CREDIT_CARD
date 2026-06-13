from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
import logging
import json
import datetime
import os

app = Flask(__name__)

# настройка JSON логирования
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "time": datetime.datetime.utcnow().isoformat(),
            "name": record.name,
            "level": record.levelname,
            "message": record.getMessage()
        }
        return json.dumps(log_record)

logger = logging.getLogger("server_v1")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)

# загрузка модели
model_path = os.path.join(os.path.dirname(__file__), 'models', 'model_v1.joblib')
try:
    model = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path}")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        logger.info(f"Received request: {json.dumps(data)}")
        
        if isinstance(data, dict):
            # спользование pandas DataFrame, чтобы pipeline scikit-learn автоматически обрабатывал имена столбцов
            features = pd.DataFrame([data])
        else:
            raise ValueError("Входные данные должны быть объектом JSON (словарем)")

        prediction = model.predict(features)
        probability = model.predict_proba(features)[0][1]

        response_data = {
            'prediction': int(prediction[0]),
            'probability': float(probability),
            'model_version': 'v1'
        }
        logger.info(f"Response: {json.dumps(response_data)}")
        return jsonify(response_data)
    except Exception as e:
        error_resp = {'error': str(e)}
        logger.error(f"Error processing request: {json.dumps(error_resp)}")
        return jsonify(error_resp), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'работает'}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=False)
from flask import Flask, render_template, request, jsonify
import requests
import json
import logging
import datetime
import os

app = Flask(__name__)

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "time": datetime.datetime.utcnow().isoformat(),
            "name": record.name,
            "level": record.levelname,
            "message": record.getMessage()
        }
        return json.dumps(log_record)

logger = logging.getLogger("client")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)

SERVER_V1_URL = os.environ.get('SERVER_V1_URL', 'http://127.0.0.1:5001/predict')
SERVER_V2_URL = os.environ.get('SERVER_V2_URL', 'http://127.0.0.1:5002/predict')

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    error = None
    input_data = ""
    selected_model = "v1"

    if request.method == 'POST':
        input_data = request.form.get('input_data', '')
        selected_model = request.form.get('model_version', 'v1')
        
        try:
            data = json.loads(input_data)
            url = SERVER_V1_URL if selected_model == 'v1' else SERVER_V2_URL
            logger.info(f"Sending request to {url}: {json.dumps(data)}")
            
            response = requests.post(url, json=data)
            response.raise_for_status()
            result = response.json()
            logger.info(f"Received response: {json.dumps(result)}")
        except json.JSONDecodeError:
            error = "Неверный формат JSON"
            logger.error("JSON Decode Error")
        except requests.RequestException as e:
            error = f"Ошибка связи с сервером: {e}"
            logger.error(error)
            
    return render_template('index.html', result=result, error=error,
                           input_data=input_data, selected_model=selected_model)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
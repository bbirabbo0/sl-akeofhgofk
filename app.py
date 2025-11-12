# app.py (중요 부분만)
import os
import pickle
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

with open("risk_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def index():
    return render_template("index.html")

import pandas as pd

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        df = pd.DataFrame([{
            "place_type": data["place_type"],
            "people_level": data["people_level"],
            "touch_level": data["touch_level"],
            "clean_level": data["clean_level"],
            "humidity_level": data["humidity_level"],
            "colonies": float(data["colonies"])
        }])

        pred = model.predict(df)[0]
        proba = model.predict_proba(df)[0].max()

        return jsonify({"risk_label": str(pred), "confidence": float(round(proba, 3))})
    except Exception as e:
        # 디버그용 로그
        import traceback; print("PREDICT ERROR:", traceback.format_exc())
        return jsonify({"error": "모델 예측 중 오류"}), 500

        return jsonify({"error": f"prediction failed: {str(e)}"}), 500


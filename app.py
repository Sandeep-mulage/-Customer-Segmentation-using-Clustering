# ===============================
# app.py  (Full Flask Project Code)
# ===============================

from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("customer_kmeans.pkl")
scaler = joblib.load("scaler.pkl")


# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction Page
@app.route("/predict", methods=["POST"])
def predict():
    try:
        income = float(request.form["income"])
        age = float(request.form["age"])
        spending = float(request.form["spending"])
        web = float(request.form["web"])
        store = float(request.form["store"])

        # Input data
        data = np.array([[income, age, spending, web, store]])

        # Scale input
        data_scaled = scaler.transform(data)

        # Predict cluster
        cluster = model.predict(data_scaled)[0]

        return render_template(
            "index.html",
            prediction=f"Customer belongs to Cluster: {cluster}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
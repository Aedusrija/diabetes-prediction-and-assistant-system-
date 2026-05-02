from flask import Flask, render_template, request, redirect, url_for, session
from flask_cors import CORS
import joblib
import numpy as np
import sqlite3
from datetime import datetime

# SHAP + plotting
import shap
import matplotlib.pyplot as plt
import base64
from io import BytesIO

app = Flask(__name__)
CORS(app)
app.secret_key = "your_secret_key"

# ================= MODEL LOADING =================
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

feature_names = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

# ================= DATABASE =================
def init_db():
    conn = sqlite3.connect("history.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            result TEXT,
            risk_level TEXT,
            risk_score REAL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ================= TIPS =================
def generate_tips(data, prediction):
    tips = []
    if float(data["BMI"]) > 25:
        tips.append("Maintain a healthy weight through diet and exercise.")
    if float(data["Glucose"]) > 140:
        tips.append("Consult your doctor about high blood sugar levels.")
    if float(data["Age"]) > 45:
        tips.append("Schedule regular check-ups and monitor blood sugar frequently.")
    if prediction == 0:
        tips.append("You're non-diabetic. Continue healthy habits.")
    else:
        tips.append("Follow a diabetic-friendly diet and medical advice.")
    return tips

# ================= ROUTES =================

@app.route("/")
def login():
    return render_template("login.html")

@app.route("/login", methods=["POST"])
def do_login():
    if request.form["username"] == "user" and request.form["password"] == "password":
        session["logged_in"] = True
        return redirect(url_for("input_page"))
    return render_template("login.html", error="Invalid credentials")

@app.route("/input")
def input_page():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # -------- Input Validation --------
    missing = []

    for k in feature_names:
        if k == "BMI":
            continue   # Skip BMI because it will be calculated

        val = request.form.get(k, "").strip()
        if not val:
            missing.append(k)

    if missing:
        error_msg = f"Please fill all required fields: {', '.join(missing)}"
        return render_template("index.html", error=error_msg)

    # -------- Prepare Data --------
    data = {}

    for k in feature_names:

        if k == "BMI":
            bmi_val = request.form.get("BMI", "").strip()

            if not bmi_val:
                height = request.form.get("Height", "").strip()
                weight = request.form.get("Weight", "").strip()

                if height and weight:
                    h = float(height) / 100
                    w = float(weight)
                    bmi_val = round(w / (h ** 2), 2)
                else:
                    return render_template("index.html",
                        error="Please enter Height and Weight to calculate BMI.")

            data[k] = float(bmi_val)

        else:
            data[k] = float(request.form[k])

    X = np.array(list(data.values())).reshape(1, -1)
    X_scaled = scaler.transform(X)

    # -------- Prediction --------
    prediction = int(model.predict(X_scaled)[0])
    result = "Diabetic" if prediction == 1 else "Non-Diabetic"

    risk_score = model.predict_proba(X_scaled)[0][1]

    if risk_score < 0.3:
        risk_level = "Low Risk"
        risk_color = "success"
    elif risk_score < 0.6:
        risk_level = "Moderate Risk"
        risk_color = "warning"
    else:
        risk_level = "High Risk"
        risk_color = "danger"

    # -------- Save History --------
    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute("SELECT risk_score FROM history ORDER BY id DESC LIMIT 1")
    last = cur.fetchone()

    comparison_msg = None
    if last:
        if risk_score < last[0]:
            comparison_msg = "📉 Your risk has reduced compared to last time."
        elif risk_score > last[0]:
            comparison_msg = "📈 Your risk has increased compared to last time."

    cur.execute(
        "INSERT INTO history (date, result, risk_level, risk_score) VALUES (?, ?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), result, risk_level, risk_score)
    )

    conn.commit()
    conn.close()

    # -------- SHAP Explanation --------
    shap_img = ""
    top_factors = []

    try:
        explainer = shap.Explainer(model, X_scaled)
        shap_values = explainer(X_scaled)

        # For binary classification, select the values for the predicted class
        if len(shap_values.values.shape) == 3:
            shap_val = shap_values.values[0, :, prediction]
        else:
            shap_val = shap_values.values[0]

        importance = np.abs(shap_val)
        sorted_idx = np.argsort(importance)

        plt.switch_backend('Agg')
        plt.figure(figsize=(7,5))
        colors = ["#e74c3c" if shap_val[i] > 0 else "#3498db" for i in sorted_idx]

        plt.barh([feature_names[i] for i in sorted_idx], importance[sorted_idx], color=colors)
        plt.title("Health Factors Affecting Your Diabetes Risk")
        plt.xticks([])

        buf = BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        plt.close()
        buf.seek(0)

        shap_img = base64.b64encode(buf.getvalue()).decode()

        top_features = sorted(
            zip(feature_names, importance),
            key=lambda x: x[1],
            reverse=True
        )[:3]

        impact_labels = ["High impact", "Moderate impact", "Low impact"]

        for i in range(len(top_features)):
            top_factors.append((top_features[i][0], impact_labels[i]))

    except Exception as e:
        print("SHAP error:", e)

    # -------- Healthy Range Comparison --------
    healthy_ranges = {
        "Glucose": (70,140),
        "BMI": (18.5,25),
        "BloodPressure": (60,90)
    }

    health_compare = []

    for key,(low,high) in healthy_ranges.items():

        value = data[key]

        status = "Normal" if low <= value <= high else "High"

        percent = min(100,int((value/high)*100))

        health_compare.append((key,percent,status))

    tips = generate_tips(data,prediction)

    glucose = data["Glucose"]
    bmi = data["BMI"]
    bp = data["BloodPressure"]
    hba1c = request.form.get("HbA1c","N/A")

    return render_template(
        "result.html",
        result=result,
        risk_level=risk_level,
        risk_color=risk_color,
        tips=tips,
        shap_img=shap_img,
        top_factors=top_factors,
        health_compare=health_compare,
        comparison_msg=comparison_msg,
        glucose=glucose,
        hba1c=hba1c,
        bmi=bmi,
        bp=bp,
        risk_score=int(risk_score*100)
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)
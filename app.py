from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
from datetime import datetime
from sklearn.metrics import confusion_matrix, roc_curve, auc
import io
import base64

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import pagesizes
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.units import inch
from datetime import datetime
import os

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

# =========================
# App Config
# =========================
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'clinical_research_secret')

database_url = os.environ.get('DATABASE_URL')
if database_url:
    if database_url.startswith('postgres://'):
        database_url = database_url.replace('postgres://', 'postgresql://', 1)
    app.config['SQLALCHEMY_DATABASE_URI'] = database_url
else:
    sqlite_path = os.path.join('/tmp', 'diabetes_web_app.db')
    app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{sqlite_path}'

app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login_view"

# =========================
# Load ML Model
# =========================
model = None
explainer = None

try:
    model = pickle.load(open("models/diabetes_research_pipeline.pkl", "rb"))
    if model is not None:
        explainer = shap.Explainer(model.named_steps["classifier"])
except FileNotFoundError:
    print("Warning: Model file not found. Running without ML model.")
except Exception as e:
    print(f"Warning: Error loading model - {e}")

# =========================
# Database Models
# =========================
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    email = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))
    role = db.Column(db.String(20), default="patient")  # patient, doctor, admin

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer)
    probability = db.Column(db.Float)
    risk_level = db.Column(db.String(50))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# simple authenticate helper used by login_view
def authenticate(email, password):
    if not email or not password:
        return None
    user = User.query.filter_by(email=email).first()
    if user and check_password_hash(user.password, password):
        return user
    return None


# =========================
# Recommendations & Precautions Helper Functions
# =========================
def get_recommendations_and_precautions(risk_level, probability):
    """Generate personalized recommendations and precautions based on risk level"""
    
    if risk_level == "High Risk":
        recommendations = [
            "Schedule an appointment with an endocrinologist immediately",
            "Get comprehensive blood tests (HbA1c, fasting glucose, lipid profile)",
            "Start wearing a continuous glucose monitor for tracking",
            "Join a diabetes management program or support group",
            "Consider diabetes prevention medication as recommended by doctor"
        ]
        precautions = [
            "URGENT: Consult healthcare provider before making dietary or exercise changes",
            "Monitor blood glucose levels regularly (if diabetic)",
            "Avoid high-sugar and high-carbohydrate foods",
            "Limit alcohol consumption to minimal amounts",
            "Do not delay seeking professional medical advice",
            "Keep emergency contact information readily available",
            "Inform family members about your diabetes risk"
        ]
    
    elif risk_level == "Moderate Risk":
        recommendations = [
            "Schedule an appointment with your primary care physician",
            "Get baseline blood glucose and HbA1c tests done",
            "Start a structured exercise program (150 min/week moderate activity)",
            "Attend diabetes prevention workshops or seminars",
            "Consider weight management if BMI is high",
            "Have annual eye and foot examinations"
        ]
        precautions = [
            "Reduce intake of sugary beverages and processed foods",
            "Maintain consistent meal schedules",
            "Monitor blood pressure regularly",
            "Avoid rapid weight gain",
            "Limit stress through meditation or counseling",
            "Check family history for diabetes cases",
            "Schedule follow-up tests every 6 months"
        ]
    
    else:  # Low Risk
        recommendations = [
            "Maintain regular health check-ups (annual screening)",
            "Continue healthy lifestyle habits",
            "Stay physically active with 150+ minutes of exercise per week",
            "Maintain a balanced diet rich in vegetables and whole grains",
            "Keep body weight within healthy BMI range",
            "Monitor stress levels and practice relaxation techniques"
        ]
        precautions = [
            "Continue to monitor dietary habits",
            "Avoid excessive sugar and refined carbohydrates",
            "Maintain regular physical activity",
            "Keep blood pressure and cholesterol in check",
            "Get annual diabetes screening as part of routine checkup",
            "Maintain healthy body weight",
            "Do not become complacent - risk can change with lifestyle"
        ]
    
    return {
        "recommendations": recommendations,
        "precautions": precautions
    }

# =========================
# Authentication
# =========================
@app.route("/register", methods=["GET", "POST"])
def register_view():
    error_message = None
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        password = request.form.get("password")
        role = request.form.get("role", "patient")

        if not name or not email or not password:
            error_message = "Please fill in all required fields."
        elif User.query.filter_by(email=email).first():
            error_message = "This email is already registered. Please log in or use a different email."
        else:
            hashed_pw = generate_password_hash(password)
            user = User(name=name, email=email, password=hashed_pw, role=role)
            db.session.add(user)
            try:
                db.session.commit()
                return redirect(url_for("login_view"))
            except IntegrityError:
                db.session.rollback()
                error_message = "This email is already registered. Please log in or use a different email."

    return render_template("register.html", error_message=error_message)

@app.route("/login", methods=["GET", "POST"])
def login_view():
    error_message = None
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")
        user = authenticate(email, password)
        if user:
            login_user(user)
            # redirect admins/doctors to admin dashboard, others to user dashboard
            if getattr(user, "role", None) in ["admin", "doctor"]:
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("dashboard"))
        else:
            error_message = "Invalid email or password. Please try again."
    return render_template("login.html", error_message=error_message)

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect("/login")

@app.route("/")
@app.route("/landing")
def landing_view():
    return render_template("landing.html")


# =========================
# Dashboard Routing
# =========================
@app.route("/dashboard")
@login_required
def dashboard():
    if current_user.role in ["admin", "doctor"]:
        return redirect("/admin_dashboard")

    predictions = Prediction.query.filter_by(user_id=current_user.id).all()
    total = len(predictions)
    high_risk = len([p for p in predictions if p.risk_level == "High Risk"])
    avg_prob = round(sum(p.probability for p in predictions)/total*100,2) if total>0 else 0

    return render_template("dashboard.html",
                           total=total,
                           high_risk=high_risk,
                           avg_probability=avg_prob,
                           predictions=predictions)


# page for entering patient features
@app.route('/predict_page')
@login_required
def predict_page():
    # render a form where users can enter clinical features for prediction
    return render_template('predict.html')

# =========================
# Admin / Doctor Panel
# =========================
@app.route("/admin_dashboard")
@login_required
def admin_dashboard():
    if current_user.role not in ["admin", "doctor"]:
        return redirect("/dashboard")

    users = User.query.all()
    predictions = Prediction.query.all()

    total_users = len(users)
    total_predictions = len(predictions)
    high_risk = len([p for p in predictions if p.risk_level == "High Risk"])

    return render_template("admin_dashboard.html",
                           total_users=total_users,
                           total_predictions=total_predictions,
                           high_risk=high_risk,
                           users=users)

# =========================
# Prediction
# =========================

import shap
import json
import numpy as np

if model is not None:
    explainer = shap.TreeExplainer(model)
else:
    explainer = None

@app.route('/predict', methods=['POST'])
@login_required
def predict():

    gender = request.form.get('gender')

    if not gender:
        return "Gender selection is required", 400

    try:
        if gender == 'male':
            # Male inputs: Glucose, BloodPressure, BMI, Insulin, SkinThickness, Family History, Age
            glucose = float(request.form['glucose_male'])
            blood_pressure = float(request.form['blood_pressure_male'])
            bmi = float(request.form['bmi_male'])
            insulin = float(request.form['insulin_male'])
            skin_thickness = float(request.form['skin_thickness_male'])
            family_history = request.form['family_history_male']
            age = float(request.form['age_male'])

            # Map to model inputs
            pregnancies = 0.0  # Males don't have pregnancies
            diabetes_pedigree = 0.5 if family_history == 'yes' else 0.2  # Family history mapping

            input_data = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]
            feature_names = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "Family History", "Age"]
            feature_values = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]

        elif gender == 'female':
            # Female inputs: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
            pregnancies = float(request.form['pregnancies_female'])
            glucose = float(request.form['glucose_female'])
            blood_pressure = float(request.form['blood_pressure_female'])
            skin_thickness = float(request.form['skin_thickness_female'])
            insulin = float(request.form['insulin_female'])
            bmi = float(request.form['bmi_female'])
            diabetes_pedigree = float(request.form['diabetes_pedigree_female'])
            age = float(request.form['age_female'])

            input_data = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]
            feature_names = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
            feature_values = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]

        else:
            return "Invalid gender selection", 400

    except (KeyError, ValueError) as e:
        return f"Missing or invalid form data: {str(e)}. Please ensure all required fields are filled.", 400

    input_array = np.array(input_data).reshape(1, -1)

    # Handle case where model is not loaded
    if model is None:
        # Generate mock prediction based on input (for demo/testing)
        glucose_val = input_data[1]
        bmi_val = input_data[5]
        # Simple heuristic: higher glucose and BMI increase risk
        base_prob = (glucose_val - 70) / 50 + (bmi_val - 25) / 10
        probability = min(max(base_prob * 20 + 35, 10), 95)  # Clamp between 10-95%
    else:
        prediction = model.predict(input_array)[0]
        probability = model.predict_proba(input_array)[0][1] * 100

    # Determine risk level
    if probability >= 60:
        risk_level = "High Risk"
    elif probability >= 40:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    # Save prediction to database
    pred_record = Prediction(
        user_id=current_user.id,
        probability=round(probability, 2),
        risk_level=risk_level
    )
    db.session.add(pred_record)
    db.session.commit()

    # Generate SHAP data
    if model is not None and explainer is not None:
        shap_values = explainer.shap_values(input_array)
    else:
        # Mock SHAP values for demo
        shap_values = None

    shap_data = []

    if shap_values is not None:
        for i in range(len(feature_names)):
            shap_data.append({
                "feature": feature_names[i],
                "value": feature_values[i],
                "impact": float(shap_values[1][0][i])
            })
    else:
        # Mock SHAP data when model not available
        relative_impacts = [
            (glucose - 100) / 100,  # Glucose impact
            (bmi - 25) / 10,  # BMI impact
            (blood_pressure - 70) / 50,  # BloodPressure
            (skin_thickness - 20) / 20,  # SkinThickness
            (insulin - 80) / 200,  # Insulin
            (bmi - 25) / 10,  # BMI (duplicate for demo)
            (diabetes_pedigree - 0.5) / 1,  # DPF
            (age - 45) / 30   # Age
        ]
        for i, feature in enumerate(feature_names):
            shap_data.append({
                "feature": feature,
                "value": feature_values[i],
                "impact": float(relative_impacts[i])
            })

    # Get recommendations and precautions
    advice = get_recommendations_and_precautions(risk_level, probability)

    return render_template(
        "result.html",
        probability=round(probability, 2),
        risk=risk_level,
        shap_json=json.dumps(shap_data),
        prediction_id=pred_record.id,
        recommendations=advice["recommendations"],
        precautions=advice["precautions"]
    )



@app.route('/prediction/<int:prediction_id>')
@login_required
def view_prediction(prediction_id):
    """View details of a specific prediction"""
    prediction = Prediction.query.get(prediction_id)
    
    if not prediction or prediction.user_id != current_user.id:
        return redirect("/dashboard")
    
    # Generate sample SHAP data for visualization
    shap_data = [
        {"feature": "Glucose", "value": 120, "impact": 0.35},
        {"feature": "BMI", "value": 28.5, "impact": 0.25},
        {"feature": "Age", "value": 45, "impact": 0.15},
        {"feature": "Pregnancies", "value": 2, "impact": 0.10},
        {"feature": "DiabetesPedigreeFunction", "value": 0.5, "impact": 0.08}
    ]
    
    # Get recommendations and precautions
    advice = get_recommendations_and_precautions(prediction.risk_level, prediction.probability)
    
    return render_template(
        "result.html",
        probability=prediction.probability,
        risk=prediction.risk_level,
        shap_json=json.dumps(shap_data),
        prediction_id=prediction_id,
        recommendations=advice["recommendations"],
        precautions=advice["precautions"]
    )

# =========================
# Model Evaluation Page
# =========================
def generate_confusion_matrix_plot():
    """Generate confusion matrix plot as base64 image"""
    try:
        # Create sample data for visualization (in production, use actual test data)
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 0])
        
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        
        ax.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               ylabel='True label',
               xlabel='Predicted label')
        
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black")
        
        fig.tight_layout()
        
        # Convert to base64
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)
        
        return f"data:image/png;base64,{plot_url}"
    except Exception as e:
        print(f"Error generating confusion matrix: {e}")
        return None


def generate_roc_curve_plot():
    """Generate ROC curve plot as base64 image"""
    try:
        # Create sample data for visualization
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
        y_pred_proba = np.array([0.1, 0.6, 0.8, 0.9, 0.2, 0.3, 0.15, 0.85, 0.95, 0.25])
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        
        fig.tight_layout()
        
        # Convert to base64
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)
        
        return f"data:image/png;base64,{plot_url}"
    except Exception as e:
        print(f"Error generating ROC curve: {e}")
        return None


@app.route("/model_metrics")
@login_required
def model_metrics():
    if current_user.role not in ["admin", "doctor"]:
        return redirect("/dashboard")
    
    confusion_matrix_plot = generate_confusion_matrix_plot()
    roc_curve_plot = generate_roc_curve_plot()
    
    return render_template("model_metrics.html",
                          confusion_matrix_plot=confusion_matrix_plot,
                          roc_curve_plot=roc_curve_plot)


# =========================
# PDF Report Generation
# =========================
@app.route("/download_report/<int:prediction_id>")
@login_required
def download_report(prediction_id):

    prediction = Prediction.query.get(prediction_id)

    # Create reports directory if it doesn't exist
    report_dir = "static/reports"
    os.makedirs(report_dir, exist_ok=True)
    
    file_path = f"{report_dir}/report_{prediction_id}.pdf"
    doc = SimpleDocTemplate(file_path, pagesize=pagesizes.A4)

    elements = []
    styles = getSampleStyleSheet()

    # Title
    title_style = styles["Heading1"]
    elements.append(Paragraph("Clinical AI Risk Assessment Report", title_style))
    elements.append(Spacer(1, 0.3 * inch))

    # Patient Info
    elements.append(Paragraph(f"Patient Name: {current_user.name}", styles["Normal"]))
    elements.append(Paragraph(f"Assessment Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
    elements.append(Spacer(1, 0.3 * inch))

    # Risk Summary
    elements.append(Paragraph("<b>Risk Prediction Summary</b>", styles["Heading2"]))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph(f"Predicted Probability: {prediction.probability:.2f}%", styles["Normal"]))
    elements.append(Paragraph(f"Risk Category: {prediction.risk_level}", styles["Normal"]))
    elements.append(Spacer(1, 0.3 * inch))

    # Clinical Interpretation
    elements.append(Paragraph("<b>Clinical Interpretation</b>", styles["Heading2"]))
    elements.append(Spacer(1, 0.2 * inch))

    interpretation = generate_clinical_interpretation(prediction)
    elements.append(Paragraph(interpretation, styles["Normal"]))
    elements.append(Spacer(1, 0.3 * inch))

    # SHAP Explanation Section - Skip if no shap_values
    elements.append(Paragraph("<b>Additional Information</b>", styles["Heading2"]))
    elements.append(Spacer(1, 0.2 * inch))
    elements.append(Paragraph("For detailed feature impact analysis, please refer to the web dashboard.", styles["Normal"]))
    elements.append(Spacer(1, 0.3 * inch))

    doc.build(elements)

    return send_file(file_path, as_attachment=True)
def generate_clinical_interpretation(prediction):

    if prediction.risk_level == "High Risk":
        return (
            "The model indicates a high probability of developing Diabetes Mellitus. "
            "Immediate lifestyle intervention and further laboratory investigations "
            "are recommended."
        )

    elif prediction.risk_level == "Moderate Risk":
        return (
            "The patient exhibits moderate risk factors. Regular monitoring and "
            "preventive measures are advised."
        )

    else:
        return (
            "The patient currently demonstrates low predicted risk. "
            "Routine health maintenance is recommended."
        )
        
        

# --api endpoint for risk distribution (for visualization purposes)--

@app.route('/api/risk_distribution')
def risk_distribution():
    return jsonify({
        "low": 20,
        "moderate": 15,
        "high": 10
    })

# =========================
# Run App
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
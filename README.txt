SMART HEALTHCARE REAL-TIME RISK PREDICTION FOR DIABETES

Overview:
- Flask web application for diabetes risk prediction and management
- Includes user login, role-based access (patient/doctor/admin), dashboard, prediction, and PDF reporting
- Uses SQLite database (instance/database.db)
- Loads a trained ML model from models/diabetes_research_pipeline.pkl and SHAP explainer

Setup:
1. Create a Python virtual environment:
   python -m venv venv
2. Activate it:
   venv\Scripts\activate (Windows)
3. Install dependencies:
   pip install -r requirements.txt
4. Run app:
   python app.py

Notes:
- Ensure `models/diabetes_research_pipeline.pkl` exists for prediction features
- If missing, the app runs but prediction may not work until model file is added
- Create admin/patient accounts via /register

GitHub:
https://github.com/Hrushik10/SMART-HEALTHCARE-REAL-TIME-RISK-PREDICTION-FOR-DIABETES
https://smart-healthcare-risk-prediction-for-23mh.onrender.com

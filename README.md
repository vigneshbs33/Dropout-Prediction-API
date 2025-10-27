Student Dropout Prediction API
==============================

Production-ready Flask API and frontends for predicting student dropout risk using trained ML models.

Features
--------
- Flask API with trained models (Logistic Regression, Random Forest, Gradient Boosting, SVM, Ensemble)
- Health, prediction, dataset info, and student browsing endpoints
- Two frontends:
  - `frontend/hybrid-index.html`: Brutalism design + full functionality
  - `static/index.html`: Simple reference frontend
- Uses real data from `data/cleaned_data_readable.csv`
- Runs on LAN (0.0.0.0) so other devices can access

Quick Start
-----------

Prerequisites:
- Python 3.12 (recommended)
- pip

Install deps:
```
pip install -r requirements.txt
```

Run server (Windows):
```
start_server.bat
```

Or manually:
```
python app.py
```

Open in browser:
- Main UI (hybrid): http://localhost:5000
- Simple UI: http://localhost:5000/api/simple
- API base: http://localhost:5000/api

On your LAN, replace localhost with your machine IP (e.g., http://192.168.x.x:5000).

API
---

Base URL: `/api`

Health
```
GET /api/health
```
Response:
```
{ "status": "ok", "model_loaded": true, "best_model": "LogisticRegression", "feature_count": 33 }
```

Predict
```
POST /api/predict
```
Body (JSON):
```
{
  "student_id": "STU001",
  "gender": "MALE",
  "department": "CS",
  "age": 20,
  "cgpa": 6.5,
  "attendance_rate": 80,
  "past_failures": 1,
  "study_hours_per_week": 12,
  "assignments_submitted": 85,
  "projects_completed": 3,
  "total_activities": 5,
  "family_income": 50000,
  "scholarship": 1,
  "extra_curricular": 1,
  "sports_participation": 0,
  "parental_education": "GRADUATE"
}
```
Response (excerpt):
```
{
  "prediction": {
    "dropout_prediction": 0,
    "dropout_probability": 0.23,
    "model_used": "LogisticRegression"
  },
  "risk_assessment": {
    "risk_score": 23.1,
    "risk_category": "LOW",
    "confidence_score": 0.88
  },
  "risk_factors": [
    {
      "feature_name": "attendance_rate",
      "feature_value": 72.5,
      "impact_score": 14.2,
      "threshold": 75,
      "status": "below_threshold",
      "is_risk": true,
      "description": "Attendance below target threshold"
    }
  ],
  "recommended_interventions": [
    { "priority": "high", "action": "Attendance improvement program", "type": "attendance_support" }
  ],
  "metadata": { "feature_count": 33 }
}
```

Students (browse real data)
```
GET /api/students?page=1&per_page=20
```
Response (excerpt):
```
{ "students": [{ "student_id": 101, "age": 20, "cgpa": 6.1, "attendance_rate": 78 }],
  "pagination": { "page": 1, "pages": 100, "per_page": 20, "total": 2000 } }
```

Student by ID
```
GET /api/students/<student_id>
```

Dataset Info
```
GET /api/dataset-info
```

Frontends
---------

- `frontend/hybrid-index.html` (default route `/`):
  - Brutalism UI, browse dataset, manual input, XAI panels, interventions
  - Points to `API_BASE = http://<your-ip>:5000/api`. Update if deploying.

- `static/index.html` (`/api/simple`): Minimal form for quick testing.

Configuration
-------------

The server binds to `0.0.0.0` by default and uses port from env var `PORT` or 5000.

Optional env vars:
```
PORT=5000
FLASK_DEBUG=True
```

Project Structure
-----------------

```
app.py                      # Flask app and API routes
models/                     # Trained models and artifacts (pkl/json)
data/                       # CSV datasets (readable/encoded)
frontend/hybrid-index.html  # Main UI (brutalism + real API)
static/index.html           # Simple UI
preprocessing.py            # Data preprocessing pipeline
model_training.py           # Training scripts
run_pipeline.py             # End-to-end pipeline runner
gemini_advisor.py           # Advice generation (ASCII-safe logging)
requirements.txt            # Python dependencies
start_server.bat            # Windows helper script
```

Develop
-------

Create venv (optional but recommended):
```
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

Run:
```
python app.py
```

Deploy Notes
------------
- Use a production WSGI server (e.g., Gunicorn/Uvicorn with ASGI via Hypercorn) behind Nginx
- Set `FLASK_DEBUG=False`
- Serve static HTML via CDN or Nginx, point to API base URL
- Restrict CORS and add auth for public deployments

License
-------
MIT



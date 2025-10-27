import requests
import json

BASE_URL = "http://localhost:5000"

# Sample student data
sample_student = {
    "student_id": "TEST001",
    "gender": "Female",
    "department": "CIVIL",
    "scholarship": "Yes",
    "parental_education": "Primary",
    "extra_curricular": "Yes",
    "age": 24,
    "cgpa": 4.08,
    "attendance_rate": 75.89,
    "family_income": 15139.0,
    "past_failures": 2,
    "study_hours_per_week": 15,
    "assignments_submitted": 67.58,
    "projects_completed": 2,
    "total_activities": 13,
    "sports_participation": 0,
}


def test_health():
    print("\n" + "=" * 60)
    print("TEST 1: Health Check")
    print("=" * 60)
    response = requests.get(f"{BASE_URL}/api/health")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))


def test_predict():
    print("\n" + "=" * 60)
    print("TEST 2: Single Student Prediction")
    print("=" * 60)
    response = requests.post(f"{BASE_URL}/api/predict", json=sample_student)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"\nRisk Score: {result.get('risk_score')}%")
    print(f"Risk Category: {result.get('risk_category')}")
    print("\nTop Risk Factors:")
    for rf in result.get('risk_factors', [])[:3]:
        print(f"  - {rf['feature_name']}: {rf['human_readable']}")
    print("\nGemini Advice:")
    advice = result.get('gemini_advice', {})
    print(f"  Immediate Actions: {len(advice.get('immediate_actions', []))}")
    print(f"  Timeline: {advice.get('timeline_to_improvement', 'N/A')}")


def test_simulate():
    print("\n" + "=" * 60)
    print("TEST 3: What-If Simulation")
    print("=" * 60)
    sim_data = {
        "student_id": "TEST001",
        "current_data": {
            "gender": "Female",
            "department": "CIVIL",
            "scholarship": 1,
            "parental_education": "Primary",
            "extra_curricular": 1,
            "age": 24,
            "cgpa": 4.08,
            "attendance_rate": 75.89,
            "family_income": 15139.0,
            "past_failures": 2,
            "study_hours_per_week": 15,
            "assignments_submitted": 67.58,
            "projects_completed": 2,
            "total_activities": 13,
            "sports_participation": 0,
        },
        "modified_data": {
            "attendance_rate": 85.0,
            "cgpa": 5.5,
        },
    }
    response = requests.post(f"{BASE_URL}/api/simulate", json=sim_data)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"\nOriginal Risk: {result.get('original_risk_score')}%")
    print(f"New Risk: {result.get('new_risk_score')}%")
    print(f"Risk Reduction: {result.get('risk_reduction')} points")


if __name__ == "__main__":
    print("\nTESTING DROPOUT PREDICTION API")
    print("=" * 60)
    try:
        test_health()
        test_predict()
        test_simulate()
        print("\n" + "=" * 60)
        print("ALL TESTS COMPLETED!")
        print("=" * 60)
    except requests.exceptions.ConnectionError:
        print("\nERROR: Cannot connect to API!")
        print("Make sure Flask server is running: python app.py")
    except Exception as e:
        print(f"\nERROR: {e}")


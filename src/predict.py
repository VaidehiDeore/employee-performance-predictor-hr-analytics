import joblib
import pandas as pd
from src.recommend import generate_recommendations


MODEL_PATH = "models/best_model.pkl"


def predict_employee(employee_data: dict) -> dict:
    model = joblib.load(MODEL_PATH)
    row_df = pd.DataFrame([employee_data])
    prediction = model.predict(row_df)[0]

    proba_text = "Not available"
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row_df)[0]
        class_names = model.classes_
        proba_map = {cls: round(float(prob) * 100, 2) for cls, prob in zip(class_names, probs)}
        proba_text = proba_map

    recommendations = generate_recommendations(employee_data, prediction)

    return {
        "predicted_band": prediction,
        "probabilities": proba_text,
        "recommendations": recommendations,
    }


if __name__ == "__main__":
    sample_employee = {
        "age": 30,
        "gender": "Female",
        "education": "Masters",
        "department": "IT",
        "experience_years": 6,
        "years_at_company": 3,
        "manager_tenure": 5,
        "monthly_salary": 70000,
        "salary_percentile_band": "Upper-Mid",
        "projects_count": 5,
        "avg_task_delay_days": 2,
        "on_time_delivery_rate": 0.87,
        "bug_count": 4,
        "code_review_score": 4.1,
        "story_points_completed": 52,
        "billable_hours_ratio": 0.81,
        "training_hours": 24,
        "certifications_count": 2,
        "internal_hackathons_participated": 1,
        "unplanned_absences": 2,
        "avg_login_hours": 8.4,
        "job_satisfaction": 4,
        "work_life_balance": 4,
        "peer_feedback_score": 4.2,
        "manager_score": 4.3,
        "kudos_count": 6,
        "promotions_in_2y": 1,
        "overtime": "No",
        "experience_band": "Mid",
        "delivery_review_interaction": 0.87 * 4.1,
        "engagement_index": (4 + 4 + 4.2) / 3,
    }

    result = predict_employee(sample_employee)
    print(result)
def generate_recommendations(employee_row: dict, predicted_band: str) -> list:
    recommendations = []

    if employee_row.get("training_hours", 0) < 12:
        recommendations.append("Assign targeted upskilling or certification program.")

    if employee_row.get("unplanned_absences", 0) > 8:
        recommendations.append("Review attendance pattern and provide manager support.")

    if employee_row.get("on_time_delivery_rate", 0) < 0.65:
        recommendations.append("Provide sprint planning and task prioritization coaching.")

    if employee_row.get("manager_score", 0) < 3:
        recommendations.append("Schedule one-on-one feedback sessions with the reporting manager.")

    if employee_row.get("work_life_balance", 0) <= 2:
        recommendations.append("Review workload and improve work-life balance support.")

    if employee_row.get("code_review_score", 5) < 3:
        recommendations.append("Recommend code quality or peer review improvement sessions.")

    if predicted_band == "High":
        recommendations.append("Consider promotion pipeline, leadership grooming, or retention planning.")
    elif predicted_band == "Medium":
        recommendations.append("Set quarterly skill development goals and monitor progress.")
    else:
        recommendations.append("Create an improvement plan with coaching, training, and monthly review.")

    return recommendations[:3]
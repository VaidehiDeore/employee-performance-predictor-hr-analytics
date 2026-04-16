import os
import sys
import pandas as pd
from flask import Flask, render_template, request

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import predict_employee


app = Flask(__name__)


def get_dashboard_stats():
    data_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "processed",
        "employee_features_cleaned.csv"
    )

    df = pd.read_csv(data_path)

    total_employees = len(df)
    high_count = int((df["perf_band_next"] == "High").sum())
    medium_count = int((df["perf_band_next"] == "Medium").sum())
    low_count = int((df["perf_band_next"] == "Low").sum())

    avg_score = round(df["performance_score"].mean(), 2)
    avg_training = round(df["training_hours"].mean(), 2)
    avg_manager = round(df["manager_score"].mean(), 2)
    avg_absence = round(df["unplanned_absences"].mean(), 2)

    return {
        "total_employees": total_employees,
        "high_count": high_count,
        "medium_count": medium_count,
        "low_count": low_count,
        "avg_score": avg_score,
        "avg_training": avg_training,
        "avg_manager": avg_manager,
        "avg_absence": avg_absence,
    }


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        age = int(request.form["age"])
        gender = request.form["gender"]
        education = request.form["education"]
        department = request.form["department"]
        experience_years = int(request.form["experience_years"])
        years_at_company = int(request.form["years_at_company"])
        manager_tenure = int(request.form["manager_tenure"])
        monthly_salary = int(request.form["monthly_salary"])
        salary_percentile_band = request.form["salary_percentile_band"]
        projects_count = int(request.form["projects_count"])
        avg_task_delay_days = float(request.form["avg_task_delay_days"])
        on_time_delivery_rate = float(request.form["on_time_delivery_rate"])
        bug_count = int(request.form["bug_count"])
        code_review_score = float(request.form["code_review_score"])
        story_points_completed = int(request.form["story_points_completed"])
        billable_hours_ratio = float(request.form["billable_hours_ratio"])
        training_hours = int(request.form["training_hours"])
        certifications_count = int(request.form["certifications_count"])
        internal_hackathons_participated = int(request.form["internal_hackathons_participated"])
        unplanned_absences = int(request.form["unplanned_absences"])
        avg_login_hours = float(request.form["avg_login_hours"])
        job_satisfaction = int(request.form["job_satisfaction"])
        work_life_balance = int(request.form["work_life_balance"])
        peer_feedback_score = float(request.form["peer_feedback_score"])
        manager_score = float(request.form["manager_score"])
        kudos_count = int(request.form["kudos_count"])
        promotions_in_2y = int(request.form["promotions_in_2y"])
        overtime = request.form["overtime"]

        if experience_years <= 2:
            experience_band = "Fresher"
        elif experience_years <= 5:
            experience_band = "Junior"
        elif experience_years <= 10:
            experience_band = "Mid"
        else:
            experience_band = "Senior"

        employee_data = {
            "age": age,
            "gender": gender,
            "education": education,
            "department": department,
            "experience_years": experience_years,
            "years_at_company": years_at_company,
            "manager_tenure": manager_tenure,
            "monthly_salary": monthly_salary,
            "salary_percentile_band": salary_percentile_band,
            "projects_count": projects_count,
            "avg_task_delay_days": avg_task_delay_days,
            "on_time_delivery_rate": on_time_delivery_rate,
            "bug_count": bug_count,
            "code_review_score": code_review_score,
            "story_points_completed": story_points_completed,
            "billable_hours_ratio": billable_hours_ratio,
            "training_hours": training_hours,
            "certifications_count": certifications_count,
            "internal_hackathons_participated": internal_hackathons_participated,
            "unplanned_absences": unplanned_absences,
            "avg_login_hours": avg_login_hours,
            "job_satisfaction": job_satisfaction,
            "work_life_balance": work_life_balance,
            "peer_feedback_score": peer_feedback_score,
            "manager_score": manager_score,
            "kudos_count": kudos_count,
            "promotions_in_2y": promotions_in_2y,
            "overtime": overtime,
            "experience_band": experience_band,
            "delivery_review_interaction": on_time_delivery_rate * code_review_score,
            "engagement_index": (job_satisfaction + work_life_balance + peer_feedback_score) / 3,
        }

        result = predict_employee(employee_data)

    return render_template("index.html", result=result)


@app.route("/dashboard")
def dashboard():
    chart_files = [
        "performance_distribution.png",
        "department_performance.png",
        "training_vs_performance.png",
        "absences_vs_performance.png",
        "manager_score_vs_performance.png",
        "correlation_heatmap.png",
        "confusion_matrix.png",
    ]

    stats = get_dashboard_stats()
    return render_template("dashboard.html", chart_files=chart_files, stats=stats)


if __name__ == "__main__":
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    app.run(debug=False, use_reloader=False, threaded=False)
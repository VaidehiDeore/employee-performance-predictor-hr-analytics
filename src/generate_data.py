import os
import numpy as np
import pandas as pd


def clamp(value, low, high):
    return max(low, min(high, value))


def generate_employee_data(num_rows: int = 1000, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)

    departments = ["HR", "IT", "Sales", "Finance", "Marketing", "Operations"]
    education_levels = ["Bachelors", "Masters", "MBA", "PhD"]
    genders = ["Male", "Female"]
    overtime_options = ["Yes", "No"]

    records = []

    for i in range(1, num_rows + 1):
        age = np.random.randint(22, 59)
        gender = np.random.choice(genders)
        department = np.random.choice(departments)
        education = np.random.choice(education_levels, p=[0.45, 0.30, 0.20, 0.05])

        experience_years = clamp(int(np.random.normal((age - 21) * 0.45, 3)), 0, 35)
        years_at_company = clamp(int(np.random.normal(experience_years * 0.5 + 1, 2)), 0, experience_years + 1)

        base_salary = {
            "HR": 38000,
            "IT": 55000,
            "Sales": 42000,
            "Finance": 50000,
            "Marketing": 45000,
            "Operations": 40000,
        }[department]

        monthly_salary = base_salary + (experience_years * 2500) + np.random.randint(-5000, 7000)
        monthly_salary = clamp(monthly_salary, 25000, 150000)

        training_hours = clamp(int(np.random.normal(18, 10)), 0, 60)
        unplanned_absences = clamp(int(np.random.normal(5, 3)), 0, 20)
        avg_login_hours = round(np.random.normal(8.2, 1.2), 1)
        avg_login_hours = clamp(avg_login_hours, 4, 13)

        projects_count = clamp(int(np.random.normal(4, 2)), 1, 10)
        avg_task_delay_days = round(np.random.normal(4, 5), 1)
        avg_task_delay_days = clamp(avg_task_delay_days, -3, 25)

        on_time_delivery_rate = round(np.random.normal(0.75, 0.14), 2)
        on_time_delivery_rate = clamp(on_time_delivery_rate, 0.30, 1.00)

        bug_count = clamp(int(np.random.normal(9, 5)), 0, 30)
        code_review_score = round(np.random.normal(3.2, 0.9), 1)
        code_review_score = clamp(code_review_score, 1.0, 5.0)

        story_points_completed = clamp(int(np.random.normal(32, 16)), 5, 100)
        billable_hours_ratio = round(np.random.normal(0.70, 0.13), 2)
        billable_hours_ratio = clamp(billable_hours_ratio, 0.30, 1.00)

        certifications_count = clamp(int(np.random.normal(1.5, 1.5)), 0, 8)
        internal_hackathons_participated = clamp(int(np.random.normal(1, 1.2)), 0, 5)

        job_satisfaction = clamp(int(np.random.normal(3.0, 1.1)), 1, 5)
        work_life_balance = clamp(int(np.random.normal(3.0, 1.1)), 1, 5)
        peer_feedback_score = round(np.random.normal(3.3, 0.9), 1)
        peer_feedback_score = clamp(peer_feedback_score, 1.0, 5.0)

        manager_score = round(np.random.normal(3.3, 1.0), 1)
        manager_score = clamp(manager_score, 1.0, 5.0)

        kudos_count = clamp(int(np.random.normal(4, 4)), 0, 25)
        promotions_in_2y = clamp(int(np.random.normal(0.3, 0.7)), 0, 3)
        manager_tenure = clamp(int(np.random.normal(5, 3)), 0, 25)

        overtime = np.random.choice(overtime_options, p=[0.48, 0.52])

        salary_percentile_band = pd.cut(
            [monthly_salary],
            bins=[0, 40000, 60000, 90000, 200000],
            labels=["Low", "Mid", "Upper-Mid", "High"]
        )[0]

        # Balanced performance logic
        performance_score = 0
        performance_score += manager_score * 10
        performance_score += peer_feedback_score * 7
        performance_score += on_time_delivery_rate * 20
        performance_score += (training_hours / 60) * 10
        performance_score += job_satisfaction * 3
        performance_score += work_life_balance * 2.5
        performance_score += (story_points_completed / 100) * 8
        performance_score += billable_hours_ratio * 6
        performance_score += certifications_count * 1.2
        performance_score += kudos_count * 0.5
        performance_score += promotions_in_2y * 2

        performance_score -= unplanned_absences * 2.2
        performance_score -= bug_count * 1.0
        performance_score -= max(avg_task_delay_days, 0) * 1.4

        if overtime == "Yes":
            performance_score -= 4 if work_life_balance <= 2 else 2

        if avg_login_hours < 6:
            performance_score -= 4
        elif avg_login_hours > 10.5:
            performance_score -= 3

        performance_score += np.random.normal(0, 5)
        performance_score = round(clamp(performance_score, 5, 100), 2)

        records.append(
            {
                "employee_id": f"EMP{i:04d}",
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
                "performance_score": performance_score,
            }
        )

    df = pd.DataFrame(records)

    # Dynamic thresholding for balanced classes
    low_threshold = df["performance_score"].quantile(0.30)
    high_threshold = df["performance_score"].quantile(0.70)

    def assign_perf_band(score):
        if score >= high_threshold:
            return "High"
        elif score >= low_threshold:
            return "Medium"
        else:
            return "Low"

    df["perf_band_next"] = df["performance_score"].apply(assign_perf_band)

    return df


def save_dataset(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    dataset = generate_employee_data(num_rows=1200)
    save_dataset(dataset, "data/raw/employee_features.csv")
    print("Synthetic employee dataset created successfully.")
    print(dataset.head())
    print("\nPerformance distribution:")
    print(dataset["perf_band_next"].value_counts())
    print(f"\nShape: {dataset.shape}")
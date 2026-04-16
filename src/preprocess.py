import os
import pandas as pd


RAW_PATH = "data/raw/employee_features.csv"
PROCESSED_PATH = "data/processed/employee_features_cleaned.csv"


def validate_ranges(df: pd.DataFrame) -> None:
    rules = {
        "experience_years": (0, 45),
        "on_time_delivery_rate": (0, 1),
        "manager_score": (1, 5),
        "peer_feedback_score": (1, 5),
        "avg_task_delay_days": (-10, 60),
        "job_satisfaction": (1, 5),
        "work_life_balance": (1, 5),
        "performance_score": (0, 100),
    }

    for col, (low, high) in rules.items():
        bad = df[(df[col] < low) | (df[col] > high)]
        print(f"{col} out_of_range rows: {len(bad)}")


def clean_dataset() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)

    print("Initial shape:", df.shape)
    print("Missing values:\n", df.isnull().sum())

    df = df.drop_duplicates(subset=["employee_id"])
    print("Shape after duplicate removal:", df.shape)

    validate_ranges(df)

    df["experience_band"] = pd.cut(
        df["experience_years"],
        bins=[-1, 2, 5, 10, 50],
        labels=["Fresher", "Junior", "Mid", "Senior"]
    )

    df["delivery_review_interaction"] = df["on_time_delivery_rate"] * df["code_review_score"]
    df["engagement_index"] = (
        df["job_satisfaction"] + df["work_life_balance"] + df["peer_feedback_score"]
    ) / 3

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Cleaned dataset saved to {PROCESSED_PATH}")

    return df


if __name__ == "__main__":
    clean_dataset()
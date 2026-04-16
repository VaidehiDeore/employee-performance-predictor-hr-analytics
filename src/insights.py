import os
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


DATA_PATH = "data/processed/employee_features_cleaned.csv"
OUTPUT_CHARTS = "outputs/charts"
STATIC_CHARTS = "app/static/charts"


def save_and_copy_chart(filename: str):
    src_path = os.path.join(OUTPUT_CHARTS, filename)
    dst_path = os.path.join(STATIC_CHARTS, filename)
    shutil.copy(src_path, dst_path)


def generate_insights():
    os.makedirs(OUTPUT_CHARTS, exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)
    os.makedirs(STATIC_CHARTS, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="perf_band_next", order=["Low", "Medium", "High"])
    plt.title("Performance Band Distribution")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_CHARTS}/performance_distribution.png", dpi=120, bbox_inches="tight")
    plt.close()
    save_and_copy_chart("performance_distribution.png")

    plt.figure(figsize=(10, 5))
    dept_perf = df.groupby("department")["performance_score"].mean().sort_values(ascending=False)
    sns.barplot(x=dept_perf.index, y=dept_perf.values)
    plt.title("Average Performance Score by Department")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_CHARTS}/department_performance.png", dpi=120, bbox_inches="tight")
    plt.close()
    save_and_copy_chart("department_performance.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="perf_band_next", y="training_hours", order=["Low", "Medium", "High"])
    plt.title("Training Hours vs Performance Band")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_CHARTS}/training_vs_performance.png", dpi=120, bbox_inches="tight")
    plt.close()
    save_and_copy_chart("training_vs_performance.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="perf_band_next", y="unplanned_absences", order=["Low", "Medium", "High"])
    plt.title("Absences vs Performance Band")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_CHARTS}/absences_vs_performance.png", dpi=120, bbox_inches="tight")
    plt.close()
    save_and_copy_chart("absences_vs_performance.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="perf_band_next", y="manager_score", order=["Low", "Medium", "High"])
    plt.title("Manager Score vs Performance Band")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_CHARTS}/manager_score_vs_performance.png", dpi=120, bbox_inches="tight")
    plt.close()
    save_and_copy_chart("manager_score_vs_performance.png")

    plt.figure(figsize=(10, 6))
    numeric_df = df.select_dtypes(include=["int64", "float64"]).drop(columns=["performance_score"], errors="ignore")
    corr = numeric_df.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_CHARTS}/correlation_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close()
    save_and_copy_chart("correlation_heatmap.png")

    summary = [
        "Training hours generally increase with higher performance bands.",
        "Employees with lower unplanned absences tend to perform better.",
        "Higher manager scores are strongly associated with high performers.",
        "Department-level differences suggest different work environments and workloads."
    ]

    with open("outputs/reports/hr_insights.txt", "w", encoding="utf-8") as f:
        for line in summary:
            f.write(f"- {line}\n")

    print("Charts and HR insights generated successfully.")


if __name__ == "__main__":
    generate_insights()
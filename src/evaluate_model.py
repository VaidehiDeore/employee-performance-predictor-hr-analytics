import os
import shutil
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split


DATA_PATH = "data/processed/employee_features_cleaned.csv"
MODEL_PATH = "models/best_model.pkl"
OUTPUT_CHARTS = "outputs/charts"
STATIC_CHARTS = "app/static/charts"


def evaluate_model():
    df = pd.read_csv(DATA_PATH)

    target = "perf_band_next"
    drop_cols = ["employee_id", "performance_score"]
    y = df[target]
    X = df.drop(columns=[target] + drop_cols)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=13, stratify=y
    )

    model = joblib.load(MODEL_PATH)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n")
    print(report)

    os.makedirs(OUTPUT_CHARTS, exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)
    os.makedirs(STATIC_CHARTS, exist_ok=True)

    cm = confusion_matrix(y_test, y_pred, labels=["Low", "Medium", "High"])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Low", "Medium", "High"]
    )
    disp.plot()
    plt.title("Confusion Matrix - Employee Performance Model")
    plt.tight_layout()

    output_file = os.path.join(OUTPUT_CHARTS, "confusion_matrix.png")
    static_file = os.path.join(STATIC_CHARTS, "confusion_matrix.png")

    plt.savefig(output_file, dpi=120, bbox_inches="tight")
    plt.close()

    shutil.copy(output_file, static_file)

    with open("outputs/reports/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write(report)

    print("Evaluation outputs saved successfully.")


if __name__ == "__main__":
    evaluate_model()13247890
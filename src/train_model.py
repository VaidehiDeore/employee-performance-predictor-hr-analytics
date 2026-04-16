import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


DATA_PATH = "data/processed/employee_features_cleaned.csv"
MODEL_PATH = "models/best_model.pkl"
REPORT_PATH = "outputs/reports/model_scores.csv"


def train_models():
    df = pd.read_csv(DATA_PATH)

    target = "perf_band_next"
    drop_cols = ["employee_id", "performance_score"]
    y = df[target]
    X = df.drop(columns=[target] + drop_cols)

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=13, stratify=y
    )

    log_pipe = Pipeline(
        steps=[
            ("pre", preprocessor),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )

    rf_pipe = Pipeline(
        steps=[
            ("pre", preprocessor),
            ("clf", RandomForestClassifier(class_weight="balanced", random_state=13)),
        ]
    )

    print("Training Logistic Regression...")
    log_pipe.fit(X_train, y_train)
    log_pred = log_pipe.predict(X_test)
    log_f1 = f1_score(y_test, log_pred, average="macro")

    print("Training Random Forest with GridSearchCV...")
    param_grid = {
    "clf__n_estimators": [100],
    "clf__max_depth": [8, None],
    "clf__min_samples_leaf": [1, 3],
}

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=13)

    gs = GridSearchCV(
        estimator=rf_pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        verbose=1,
    )
    gs.fit(X_train, y_train)

    best_rf = gs.best_estimator_
    rf_pred = best_rf.predict(X_test)
    rf_f1 = f1_score(y_test, rf_pred, average="macro")

    scores_df = pd.DataFrame(
        {
            "model": ["Logistic Regression", "Random Forest"],
            "macro_f1": [log_f1, rf_f1],
        }
    ).sort_values(by="macro_f1", ascending=False)

    os.makedirs("outputs/reports", exist_ok=True)
    scores_df.to_csv(REPORT_PATH, index=False)

    best_model = best_rf if rf_f1 >= log_f1 else log_pipe

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print("\nModel comparison:")
    print(scores_df)
    print(f"\nBest model saved to {MODEL_PATH}")

    return best_model


if __name__ == "__main__":
    train_models()
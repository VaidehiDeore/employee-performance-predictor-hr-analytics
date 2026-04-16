import argparse
from src.generate_data import generate_employee_data, save_dataset
from src.preprocess import clean_dataset
from src.train_model import train_models
from src.evaluate_model import evaluate_model
from src.insights import generate_insights


def run_all():
    df = generate_employee_data(num_rows=1200)
    save_dataset(df, "data/raw/employee_features.csv")
    clean_dataset()
    train_models()
    evaluate_model()
    generate_insights()
    print("Full pipeline completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=str, default="all")
    args = parser.parse_args()

    if args.step == "data":
        df = generate_employee_data(num_rows=1200)
        save_dataset(df, "data/raw/employee_features.csv")
        print("Data generation complete.")
    elif args.step == "preprocess":
        clean_dataset()
    elif args.step == "train":
        train_models()
    elif args.step == "evaluate":
        evaluate_model()
    elif args.step == "insights":
        generate_insights()
    else:
        run_all()
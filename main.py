from src.data_preprocessing import load_and_preprocess
from src.model_training import train_model
from src.evaluation import evaluate_model


def main():
    print("Loading and preprocessing data...")

    X_train, X_test, y_train, y_test = load_and_preprocess(
        "dataset/credit_data.csv"
    )

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess(path):

    data = pd.read_csv(path)

    print(data.columns)

    # TARGET COLUMN
    X = data.drop("default", axis=1)
    y = data["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test
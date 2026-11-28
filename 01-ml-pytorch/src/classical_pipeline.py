"""Train and evaluate a mixed-feature binary classifier on synthetic data."""

from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import pandas as pd


def main() -> None:
    numeric, labels = make_classification(
        n_samples=1_000,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )
    frame = pd.DataFrame(
        numeric, columns=["income", "account_age", "usage", "debt"]
    )
    frame["region"] = pd.Series(["north", "south", "east", "west"])[
        (frame.index % 4)
    ].to_numpy()

    numeric_features = ["income", "account_age", "usage", "debt"]
    categorical_features = ["region"]
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )
    x_train, x_test, y_train, y_test = train_test_split(
        frame, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    print(f"Test ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")


if __name__ == "__main__":
    main()

"""Modelis: apmāca klasifikatoru un novērtē precizitāti."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')


DATA = Path(__file__).with_name("tirs.csv")


def _majority_baseline(y_train: pd.Series, y_test: pd.Series) -> tuple[float, int]:
    majority_class = int(y_train.mode().iloc[0])
    baseline_acc = float((y_test == majority_class).mean())
    return baseline_acc, majority_class


def _top2_columns(feature_names: list[str], importances: list[float]) -> list[tuple[str, float]]:
    by_col: dict[str, float] = defaultdict(float)
    for name, importance in zip(feature_names, importances, strict=True):
        name = name.split("__", 1)[-1]
        original_col = name.split("_", 1)[0]
        by_col[original_col] += float(importance)
    return sorted(by_col.items(), key=lambda x: x[1], reverse=True)[:2]


def main() -> None:
    df = pd.read_csv(DATA)

    y = df["Survived"]
    X = df.drop(columns=["Survived"])

    num_cols = [c for c in ["Pclass", "Age", "SibSp", "Parch", "Fare"] if c in X.columns]
    cat_cols = [c for c in ["Sex", "Embarked"] if c in X.columns]

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    clf = Pipeline(steps=[("preprocess", preprocess), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    baseline_acc, majority_class = _majority_baseline(y_train, y_test)

    print(f"Testa precizitāte (accuracy): {acc:.3f}")
    print(f"Bāzes līnija (vienmēr prognozē '{majority_class}'): {baseline_acc:.3f}")

    feature_names = clf.named_steps["preprocess"].get_feature_names_out().tolist()
    importances = clf.named_steps["model"].feature_importances_.tolist()
    top2 = _top2_columns(feature_names, importances)

    print("Svarīgākās 2 kolonnas (pēc iezīmju svarīguma):")
    for col, importance in top2:
        print(f"- {col}: {importance:.4f}")

    wrong_idx = (y_test.reset_index(drop=True) != pd.Series(y_pred)).to_numpy().nonzero()[0]
    if len(wrong_idx) == 0:
        print("Modelis nekļūdījās uz testa kopas (reti, bet iespējams).")
        return

    i = int(wrong_idx[0])
    row = X_test.reset_index(drop=True).iloc[i]
    print("Piemērs, kur modelis kļūdās (1 rinda no testa kopas):")
    print(row.to_dict())
    print(f"Patiesā klase: {int(y_test.reset_index(drop=True).iloc[i])}")
    print(f"Modeļa prognoze: {int(y_pred[i])}")


if __name__ == "__main__":
    main()


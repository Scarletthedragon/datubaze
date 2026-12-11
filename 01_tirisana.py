"""Datu tīrīšana: titanic.csv -> tirs.csv.

Skripts nolasa neapstrādātus datus un saglabā sakārtotu failu tirs.csv.
Oriģinālo failu (titanic.csv) tas nemaina.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')


RAW = Path(__file__).with_name("titanic.csv")
OUT = Path(__file__).with_name("tirs.csv")


def _step(name: str, before: int, after: int) -> None:
    removed = before - after
    print(f"{name}: {before} -> {after} (izņemts {removed})")


def main() -> None:
    df = pd.read_csv(RAW)
    print(f"Fails: {RAW.name}")
    print(f"Rindu skaits sākumā: {len(df)}")

    # Izmetu precīzus dublikātus, lai vienas un tās pašas rindas netiktu skaitītas divreiz.
    before = len(df)
    df = df.drop_duplicates()
    _step("1) drop_duplicates", before, len(df))

    # Izmetu rindas bez mērķa kolonnas Survived, jo modelim vajag zināmas atbildes.
    before = len(df)
    df = df.dropna(subset=["Survived"])
    _step("2) dropna Survived", before, len(df))

    # Pārveidoju skaitliskās kolonnas uz numeric, lai modelis nesaņemtu tekstu kā skaitļus.
    for col in ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Noņemu ID un ļoti trokšņainas kolonnas, lai samazinātu nevajadzīgu sarežģītību.
    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")
    print("3) drop columns: PassengerId, Name, Ticket, Cabin")

    # Aizpildu trūkstošās vērtības ar mediānu/modu, lai nezaudētu daudz rindu.
    missing_age = int(df["Age"].isna().sum())
    missing_fare = int(df["Fare"].isna().sum())
    missing_embarked = int(df["Embarked"].isna().sum())
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = (
        df["Embarked"]
        .fillna(df["Embarked"].mode(dropna=True).iloc[0])
        .astype(str)
        .str.strip()
    )
    print(f"4) fillna: Age({missing_age}), Fare({missing_fare}), Embarked({missing_embarked})")

    # Izmetu rindas ar atlikušām tukšām vērtībām svarīgajās kolonnās, lai apmācība neuzkārtosies.
    before = len(df)
    df = df.dropna(subset=["Survived", "Pclass", "Sex", "Age", "Fare", "Embarked"])
    _step("5) dropna required", before, len(df))

    # Pārliecinājos, ka mērķa kolonna ir 0/1 vesels skaitlis, jo tas ir klasifikācijas uzdevums.
    df["Survived"] = df["Survived"].astype(int)

    df.to_csv(OUT, index=False)
    print(f"Rindu skaits beigās: {len(df)}")
    print(f"Saglabāts: {OUT.name}")


if __name__ == "__main__":
    main()


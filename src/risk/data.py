from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CAT = ["home_ownership", "loan_purpose"]
TARGET = "default"
SEED = 42


def load(path=None):
    return pd.read_csv(path or ROOT / "data" / "raw" / "credit_risk.csv")


def split(df):
    """60 / 20 / 20 stratified train / validation / test."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=SEED)
    return train, val, test


def make_preprocessor(df):
    num = [c for c in df.columns if c not in CAT + [TARGET]]
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])


def xy(df):
    return df.drop(columns=[TARGET]), df[TARGET].to_numpy()

"""Wczytanie, czyszczenie i podział danych (notatnik 02_preprocessing)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path: Path = config.DATA_RAW) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Usuwa `id`, cechy spoza wywiadu klinicznego (config.DROPPED_COLS) i rekord `gender = Other`;
    nieprawdopodobne BMI (poza config.BMI_PLAUSIBLE) zamienia na brak - uzupełnia je potem pipeline."""
    df = df[df.gender != "Other"].reset_index(drop=True)
    df = df.drop(columns=config.DROPPED_COLS, errors="ignore")
    lo, hi = config.BMI_PLAUSIBLE
    df["bmi"] = df.bmi.where(df.bmi.between(lo, hi))
    return df


def split(df: pd.DataFrame):
    """Podział 80/20 ze stratyfikacją po zmiennej celu."""
    X = df[config.FEATURE_COLS]
    y = df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)

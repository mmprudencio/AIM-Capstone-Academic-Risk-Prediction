"""Reconstruct the UCI data split and frozen feature definitions."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
TARGET = "low_performance"

def _portuguese_csv(raw_zip: bytes) -> bytes:
    with ZipFile(BytesIO(raw_zip)) as archive:
        matches = [n for n in archive.namelist() if n.endswith("student-por.csv")]
        if len(matches) == 1:
            return archive.read(matches[0])
        for member in archive.namelist():
            if member.lower().endswith(".zip"):
                try:
                    return _portuguese_csv(archive.read(member))
                except FileNotFoundError:
                    continue
    raise FileNotFoundError("student-por.csv not found in the UCI ZIP")

def load_data(local_csv: Path | None = None):
    if local_csv is not None:
        df = pd.read_csv(local_csv, sep=";")
    else:
        with urlopen(URL, timeout=45) as response:
            df = pd.read_csv(BytesIO(_portuguese_csv(response.read())), sep=";")
    if df.shape != (649, 33):
        raise ValueError(f"Unexpected source shape: {df.shape}")
    if df.isna().any().any() or df.duplicated().any():
        raise ValueError("Unexpected missing values or duplicate records")
    df[TARGET] = (df["G3"] < 10).astype(int)
    if int(df[TARGET].sum()) != 100:
        raise ValueError("Unexpected target count")
    return df

def engineered(df):
    out = df.copy()
    out["parent_education_avg"] = (out.Medu + out.Fedu) / 2
    out["academic_failure_history"] = (out.failures > 0).astype(int)
    out["limited_study_time"] = (out.studytime == 1).astype(int)
    out["education_support_count"] = (out.schoolsup == "yes").astype(int) + (out.famsup == "yes").astype(int)
    out["grade_change"] = out.G2 - out.G1
    return out

def split_scenarios(df, manifest):
    y = df[TARGET]
    train, test = train_test_split(df.index, test_size=0.20, random_state=42, stratify=y)
    assert len(train) == 519 and len(test) == 130 and not set(train).intersection(test)
    assert y.loc[train].sum() == 80 and y.loc[test].sum() == 20
    frames = {"Model A": df, "Model B": engineered(df)}
    result = {}
    for name, frame in frames.items():
        features = manifest["models"][name]["features"]
        assert not {"G3", TARGET}.intersection(features)
        if name == "Model A":
            assert not {"G1", "G2", "grade_change"}.intersection(features)
        X = frame.loc[:, features]
        assert X.shape == (649, 30 if name == "Model A" else 37)
        result[name] = (X.loc[train], X.loc[test], y.loc[train], y.loc[test])
    return result

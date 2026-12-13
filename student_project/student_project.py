# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

TARGET = "at_risk"
GRADE_COLUMNS = ["G1", "G2", "G3"]
# -------------------------
# Section A: Data Loading
# -------------------------
def _detect_separator(path):
    ''' In the full dataset, ";" is used
     as a separator and in the mini, "," is used.
     needed to read since separator is specified. '''
    with open(path, "r") as f:
        header = f.readline()
    if header.count(";") > header.count(","):
        return ";"
    return ","

def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    if path is None:
        candidates = [
            "student-mat-mini.csv",
            os.path.join("datasets", "student-mat-mini.csv"),
            os.path.join("datasets", "student-mat.csv"),
            "student-mat.csv",
        ]
        path = None
        for name in candidates:
            for base in [Path(__file__).resolve().parent.parent, Path.cwd()]:
                full = base / name
                if full.exists():
                    path = full
                    break
            if path is not None:
                break
        if path is None:
            raise FileNotFoundError(
                "Could not find student-mat-mini.csv or student-mat.csv"
                "in the rpeo root or in datasets/"
            )
        
    sep = _detect_separator(path)
    return pd.read_csv(path, sep=sep)
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    
# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: done!
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences":float(df["absences"].median()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)

def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()

    # Creating the target col
    y = (df["G3"] < 10).astype(int)

    # drop grade cols
    drop_cols = [c for c in GRADE_COLUMNS + [TARGET] if c in df.columns]
    X = df.drop(columns=drop_cols)

    # missing vals
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    for c in numeric_cols:
        if X[c].isnull().any():
            X[c] = X[c].fillna(X[c].median())
    for c in categorical_cols:
        if X[c].isnull().any():
            X[c] = X[c].fillna(X[c].mode().iloc[0])
    
    # One hto encoding for cat vars
    if categorical_cols:
        X[categorical_cols] = X[categorical_cols].astype(object)
        X = pd.get_dummies(X, columns = categorical_cols, dtype = int)
    
    # Make each constant cols 0. Minmax scaling ecah col to [0,1].
    X = X.astype(float)
    for c in X.columns:
        col_min = X[c].min()
        col_max = X[c].max()
        if col_max > col_min:
            X[c] = (X[c] - col_min) / (col_max - col_min)
        else:
            X[c] = 0.0
    
    # Attach the target.
    X[TARGET] = y.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    model = Pipeline([("classifier", GradientBoostingClassifier())])
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    raise NotImplementedError(
        "train_gb_pipeline() not implemented. Build a pipeline with a 'preprocessor' step and fit it."
    )


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        raise NotImplementedError("DecisionTree.fit not implemented (student task)")

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        raise NotImplementedError("DecisionTree.predict not implemented (student task)")


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        raise NotImplementedError("RandomForest.fit not implemented (student task)")

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        raise NotImplementedError("RandomForest.predict not implemented (student task)")

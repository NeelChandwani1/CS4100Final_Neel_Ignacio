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
# Section B: Gradient Boosting Pipeline (Broken starter --> should be fixed)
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
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
        from sklearn.compose import ColumnTransformer
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")
    
    if X_train is None or y_train is None:
        raise ValueError("train_gb_pipeline needs X_train and y_train.")
    
    X_train = pd.DataFrame(X_train)

    numeric_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_steps = Pipeline([
            ("impute", SimpleImputer(strategy = "median")),
            ("scale", MinMaxScaler()),
        ])
        # Note: may need double parentheses for append
        transformers.append(("num", numeric_steps, numeric_cols))
    if categorical_cols:
        categorical_steps = Pipeline([
            ("impute", SimpleImputer(stretegy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown = "ignore")),
        ])
        # Same note about double parentheses (check if test failed or error when running)
        transformers.append(("cat", categorical_steps, categorical_cols))

    preprocessor = ColumnTransformer(transformers)

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    model = Pipeline([("preprocessor", preprocessor), ("classifier", GradientBoostingClassifier(random_state = 42))])
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    model.fit(X_train, y_train)
    return model
    raise NotImplementedError(
        "train_gb_pipeline() not implemented. Build a pipeline with a 'preprocessor' step and fit it."
    )


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------

def _majority_label(labels):
    '''
    Find the most common label in a group of examples.
    Ties (labels occuring equally often) would go into the smallest label,
      so the result is the same every run.
    '''
    counts = Counter(labels)
    best_count = max(counts.values())
    return min(label for label, count in counts.items() if count == best_count)

def _gini(labels):
    '''
    Calculates the Gini impurity of a group of labels.
    Gini = 1 - Sum(p_i^2). 0 means set is pure, while higher means more mix.
    '''
    n = len(labels)
    if n == 0:
        return 0.0
    total = 0.0
    for count in Counter(labels).values():
        p = count / n
        total += p * p
    return 1.0 - total

class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Initializes a decision tree with max depth.

        Each node will ask if feature f <= threshold.
        Split chosen at each node is the one with the lowest weighted Gini impurity of
        the two child subsets, where each child's Gini is weighted by frac of examples
        going to it.

        max_depth limits how deep the tree can go (None = no limit)
        Tree is stored in self.tree as nested dicts
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree
        Trains the decision tree using the features and labels.

        Converts input feats to a numpy array, checks that num of feat rows
        match num of labels, and recursively starts building tree from root node.
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError("X and y must have same number of row.s")
        if len(y) == 0:
            raise ValueError("Cannot fit DecisionTree with no examples")
        self.tree = self._build(X, y, depth = 0)
        # raise NotImplementedError("DecisionTree.fit not implemented (student task)")

    def _best_split(self, X, y):
        '''
        Searches for the best feat and threshold to divide.

        Try every feature and midpoint between values. 
        Return (feature, threshold, weighted_gini) for split w/ lowest weighted Gini
        Return None if no feats can successfully split the data.
        '''
        n_rows, n_features = X.shape
        best = None
        for f in range(n_features):
            values = np.unique(X[:, f])
            if len(values) < 2:
                continue
            thresholds = (values[:-1] + values[1:]) / 2.0
            for t in thresholds:
                left_mask = X[:, f] <= t
                y_left = y[left_mask]
                y_right = y[~left_mask]
                weighted = (len(y_left) / n_rows) * _gini(y_left) + (len(y_right) / n_rows) * _gini(y_right)
                if best is None or weighted < best[2]:
                    best = (f, t, weighted)
        return best
    
    def _build(self, X, y, depth):
        '''
        Recusrively builds decision tree.
        
        At each node, finds the majority label and check whether
        current group of examples should become a leaf. If conditions
        to stop are not met, best available split is selected and method
        is called again for both groups of children.

        Each leaf stores majority label of its exampels, which is used
        when making predictions.
        '''
        label = _majority_label(y)

        # stops is if at pure node, reached depth limit, or not enough examples to split.
        if len(set(y)) == 1:
            return {"leaf": True, "label": label}
        if self.max_depth is not None and depth >= self.max_depth:
            return {"leaf": True, "label": label}
        if len(y) < 2:
            return {"leaf": True, "label": label}
        
        split = self._best_split(X, y)
        
        # stops if no split exists or if the bets split does not lowest Gini
        if split is None or split[2] >= _gini(y):
            return {"leaf": True, "label": label}
        
        f, t, _ = split
        left_mask = X[:, f] <= t
        # Create internal node and build child branches.
        return {
            "leaf": False,
            "feature": f,
            "threshold": t,
            "left": self._build(X[left_mask], y[left_mask], depth + 1),
            "right": self._build(X[~left_mask], y[~left_mask], depth + 1),
        }
    
    def _predict_row(self, row):
        '''
        Predicts the label for a single example.
        Star at the root and fololw tree's branches based on
        whether example's feat value is below or above the threshold
        at each node.
        
        When a leaf is reachd, its label is returned as the prediction.
        '''
        node = self.tree

        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["label"]

    def predict(self, X):
        """
        Generates predictions for collection of examples.

        Converts input feats into numpy array and applies _predict_row to each ex.

        Returns predicted labels as numpy array.
        """
        if self.tree is None:
            raise ValueError("DecisionTree has to be fit before predict call")
        
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_row(row) for row in X])

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42, max_features = "sqrt"):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)

        Random forest gets built from DecisionTree

        For each of the n_estimators trees:
            - Bagging (bootstrapping): draw sample_size examples from
              the training set at random with replacement.
            - Random feats: give tree random subset of feats from n feats,
              so the trees are different from eachother.
        predict() takes majority vote of all trees for each row.

        max_features is how many features each tree sees (hyperparameter check tests)
        More feats make the trees more alike. Less feats make tree weaker.

        After fit():
            self.trees              list of fitted DecisionTree instances
            self.feature_subsets    feat indices that each tree was trained on
            self.bootstrap_indices  row indices that each tree's bootstrap samp used
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []
        self.max_features = max_features
        self.feature_subsets = []
        self.bootstrap_indices = []

    def fit(self, X, y):
        """
        Trains random forst by creating multiple decision trees.

        Converts input to numpy arrays then determines num of training rows
        and available feats.

        For each tree, randomly selects training rows w/ replacement and 
        randomly selects feats w/o replacement.

        new DecisionTree trained using selected rows and feeats.
        Fitted tree and indices used to train it are stored for future predictions.

        Returns fitted RandomForest.
        """
        X = np.asarray(X, dtype = float)
        y = np.asarray(y)
        n_rows, n_features = X.shape
        if n_rows != len(y):
            raise ValueError("X and y must have same number of rows.")
        
        sample_size = n_rows if self.sample_size is None else int(self.sample_size)
        n_sub_features = self._n_sub_features(n_features)
        rng = np.random.RandomState(self.random_state)

        self.trees = []
        self.feature_subsets = []
        self.bootstrap_indices = []
        for _ in range(self.n_estimators):
            # Boostrap samp: rows picked with replacement
            rows = rng.choice(n_rows, size = sample_size, replace = True)
            # Random feat subset: feats picked w/o replacement
            features = np.sort(rng.choice(n_features, size = n_sub_features, replace = False))

            tree = DecisionTree(max_depth = self.max_depth)
            tree.fit(X[rows][:, features], y[rows])

            self.trees.append(tree)
            self.feature_subsets.append(features)
            self.bootstrap_indices.append(rows)
        return self
    
    def _n_sub_features(self, n_features):
        '''
        Determines how many feats each tree gets from self.max_features

        Result kept between 1 and total num of available feats (each tree gets valid subset)
        '''
        mf = self.max_features
        if mf is None:
            k = n_features
        elif mf == "sqrt":
            k = int(round(np.sqrt(n_features)))
        elif isinstance(mf, float):
            if not 0 < mf <= 1:
                raise ValueError("A float max_features must be in (0,1].")
            k = int(round(mf * n_features))
        elif isinstance(mf, int):
            k = mf
        else:
            raise ValueError("max_features must be a 'sqrt', int, float, or None.")
        return min(n_features, max(1, k))
    
    def _all_votes(self, X):
        '''
        (n_estimators, n_rows): each tree's prediction for each row

        Collects predictions made by every decision tree.

        Each tree predicts labels for all input rows using same feat subset

        Returns two dimensional array: 
            - each row --> decision tree
            - each col --> input example
        '''
        if not self.trees:
            raise ValueError("RandomForest has to be fit before a predict")
        X = np.asarray(X, dtype = float)
        return np.array([
            tree.predict(X[:, features])
            for tree, features in zip(self.trees, self.feature_subsets)
        ])

    def predict(self, X):
        """
        Predicts labels for the input examples w/ majority voting
        
        Collects predictions from all decision trees.
        For each example:
            - Finds label that received most votes.
            - If tie, smallest label is selected.
        
        Returns predictions as numpy array.
        
        """
        votes = self._all_votes(X)
        return np.array([
            _majority_label(votes[:, i]) 
            for i in range(votes.shape[1])
        ])
        raise NotImplementedError("RandomForest.predict not implemented (student task)")
    
    def predict_proba(self, X):
        '''
        Estimates class probabiltiies using the votes from all the trees.

        Calculates fraction of trees that vote for each class
        Columns: [class 0, class 1].
        Only used to get ROC-AUC
        predict() is the majority vote

        Returns two-col array w/ estimated probs for class 0 and class 1.
        '''
        votes = self._all_votes(X)

        p1 = (votes == 1).mean(axis = 0)
        return np.column_stack([1.0 - p1, p1])
    
# ---------------
# Section B + C Metrics Evaluation and Metrics (Gradient Boosting and Random Forest)
# ---------------
    
def evaluate_models(path = None, test_size = 0.3, random_state = 42):
    '''
    Evaluates the Gradient Boosting and Random Forest models against
    baseline classifier using held out set.

    Loads and preprocesses dataset, then divides it into stratified training
    and validation sets to keep class proportions

    Trains DummyClassifier as a baseline, then Gradient Boosting and RF models.

    Each model is evaled using F1 score and ROC_AUC to measure classification performance.

    Returns dict containing training and validation sizes, positive class rate,
    and eval metrics for each model

    path controls where dataset loaded from
    test_size determines proportion of data kept for validation
    random_state controls random splot for resutls
    '''
    from sklearn.model_selection import train_test_split
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import f1_score, roc_auc_score

    # Load dataset and prepare for model training
    df = load_data(path)
    proc = preprocess_data(df)

    # Separate input feats from target var
    X = proc.drop(columns = [TARGET])
    y = proc[TARGET]

    # Splot data while keeping proportion of each target class
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size = test_size, random_state = random_state, stratify = y
    )

    # train baseline classifier always predicting most common class
    dummy = DummyClassifier(strategy = "most_frequent").fit(X_tr, y_tr)
    dummy_f1 = f1_score(y_val, dummy.predict(X_val), zero_division = 0)

    # train the gradient boosting model and evaluate predictions
    gb = train_gb_pipeline(X_tr, y_tr)
    gb_f1 = f1_score(y_val, gb.predict(X_val), zero_division = 0)
    gb_auc = roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1])

    # init and train the random forest using the same training data.
    rf = RandomForest(n_estimators = 25, max_depth = None, random_state = random_state, max_features = 1 / 3)
    rf.fit(X_tr.values, y_tr.values)
    # Evaluate RF using predicted labels and probabilities.
    rf_f1 = f1_score(y_val, rf.predict(X_val.values), zero_division = 0)
    rf_auc = roc_auc_score(y_val, rf.predict_proba(X_val.values)[:, 1])

    # Collect the dataset info and model performance metrics.
    return {
        "n_train": len(y_tr),
        "n_val": len(y_val),
        "val_positive_rate": float(y_val.mean()),
        "dummy_f1": float(dummy_f1),
        "gb_f1": float(gb_f1),
        "gb_roc_auc": float(gb_auc),
        "rf_f1": float(rf_f1),
        "rf_roc_auc": float(rf_auc),
    }

if __name__ == "__main__":
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else None
    results = evaluate_models(data_path)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key:>18}: {value:.3f}")
        else:
            print(f"{key:>18}: {value}")

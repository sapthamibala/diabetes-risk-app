"""
joint_models.py - shared modelling helpers for the joint (UCI + CDC) models.

Used by notebooks 11-13 and by the Streamlit app, so every model is built, weighted,
thresholded and scored in exactly the same way.
"""

import inspect
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import joint_data as jd

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def scaled_pipeline(model):
    """For logistic regression and neural networks.
    1. Standardise each column using only the rows where it is filled (NaNs are ignored when fitting).
    2. Fill the empty cells with 0, which after scaling means "average value": the dataset-specific
       columns then carry no information for rows of the other dataset, and the source flag tells the
       model which dataset a row comes from."""
    return Pipeline([("scale", StandardScaler()),
                     ("impute", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)),
                     ("model", model)])


def tree_pipeline(model):
    """For tree models: no scaling needed; empty cells become -1, a value no real answer uses."""
    return Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True)),
                     ("model", model)])


def fit_weighted(pipeline, X, y, weights, random_state=jd.RANDOM_STATE):
    """Fit a pipeline with per-row weights.
    Older scikit-learn versions (before 1.7, e.g. Colab's 1.6) do not accept weights for neural networks;
    in that case we draw a weighted resample of the training rows, which has the same effect on average."""
    model = pipeline.named_steps["model"]
    accepts = "sample_weight" in inspect.signature(model.fit).parameters
    if accepts:
        return pipeline.fit(X, y, model__sample_weight=weights)
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(y), size=len(y), replace=True, p=weights / weights.sum())
    return pipeline.fit(X.iloc[idx], np.asarray(y)[idx])


class SeedAveragedMLP(ClassifierMixin, BaseEstimator):
    """Model 1: a multi-layer perceptron whose prediction is the average of `n_seeds` identical networks
    trained from different random starting weights.

    A single network trained on only 200 UCI patients is unstable: its UCI ROC-AUC varied from 0.90 to 0.95
    depending only on the random seed. Averaging several runs removes most of that randomness (seed ensembling).
    """

    def __init__(self, hidden_layer_sizes=(64, 32), alpha=1e-3, n_seeds=5, max_iter=200, random_state=0):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.n_seeds = n_seeds
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        """Train `n_seeds` networks (weighted; a weighted resample on scikit-learn versions without weights)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.networks_ = []
        native = "sample_weight" in inspect.signature(MLPClassifier.fit).parameters
        for i in range(self.n_seeds):
            net = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha, early_stopping=True,
                                max_iter=self.max_iter, random_state=self.random_state + i)
            if sample_weight is None:
                net.fit(X, y)
            elif native:
                net.fit(X, y, sample_weight=sample_weight)
            else:   # older scikit-learn: weighted resample, a different one for each network
                rng = np.random.default_rng(self.random_state + i)
                idx = rng.choice(len(y), size=len(y), replace=True, p=sample_weight / sample_weight.sum())
                net.fit(X[idx], y[idx])
            self.networks_.append(net)
        return self

    def predict_proba(self, X):
        """Average probability of the networks, as [P(no diabetes), P(diabetes)]."""
        X = np.asarray(X, dtype=float)
        p = np.mean([net.predict_proba(X)[:, 1] for net in self.networks_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        """Class label at the 0.5 cut-off (the app uses its own per-dataset cut-offs instead)."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Metrics and thresholds
# ---------------------------------------------------------------------------
def evaluate(y_true, prob, threshold=0.5):
    """Ranking metrics (ROC-AUC, PR-AUC) and metrics at `threshold` (recall, precision, specificity, F1, accuracy)."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"roc_auc": roc_auc_score(y_true, prob),
            "pr_auc": average_precision_score(y_true, prob),
            "recall": recall_score(y_true, pred, zero_division=0),
            "precision": precision_score(y_true, pred, zero_division=0),
            "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
            "f1": f1_score(y_true, pred, zero_division=0),
            "accuracy": accuracy_score(y_true, pred)}


def best_threshold(y_true, prob):
    """Threshold with the highest F1 score on the selection rows (never the test set).
    If several thresholds tie for the best F1 (common with small data), the middle of the tied range is used,
    which is more robust than picking its lowest or highest end."""
    scores = np.array([f1_score(y_true, (prob >= t).astype(int), zero_division=0) for t in THRESHOLD_GRID])
    tied = THRESHOLD_GRID[np.isclose(scores, scores.max())]
    return float(np.round(np.median(tied), 2))


def per_source_auc(frame, prob_col):
    """ROC-AUC on UCI rows and CDC rows separately, plus their mean (used to compare settings)."""
    out = {s: roc_auc_score(frame.loc[frame.source == s, jd.TARGET], frame.loc[frame.source == s, prob_col])
           for s in jd.SOURCES}
    out["mean"] = float(np.mean([out[s] for s in jd.SOURCES]))
    return out


def predict_frame(model, frame):
    """Probability of diabetes for every row of `frame` (joint features)."""
    return model.predict_proba(frame[jd.FEATURES])[:, 1]


def uci_oof(make_model, joint, n_splits=5):
    """Out-of-fold predictions for the 200 UCI training/validation patients.
    For each fold, a joint model is trained on ALL CDC training rows + the other 4/5 of the UCI patients,
    then predicts the held-out UCI patients. Returns probabilities aligned with jd.uci_cv_rows(joint)."""
    from sklearn.model_selection import StratifiedKFold
    uci = jd.uci_cv_rows(joint)
    cdc_train = joint[(joint["source"] == "CDC") & (joint["split"] == "train")]
    oof = np.zeros(len(uci))
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=jd.RANDOM_STATE)
    for tr, te in folds.split(uci, uci[jd.TARGET]):
        rows = pd.concat([cdc_train, uci.iloc[tr]])
        model = fit_weighted(make_model(), rows[jd.FEATURES], rows[jd.TARGET], jd.balanced_weights(rows))
        oof[te] = predict_frame(model, uci.iloc[te])
    return oof


def selection_frame(joint, uci_oof_probs, cdc_val_probs):
    """One table holding the rows used for every selection step (thresholds, blend weights, tuning):
    UCI = 200 out-of-fold predictions, CDC = validation predictions."""
    uci = jd.uci_cv_rows(joint)[["row_id", "source", jd.TARGET]].assign(prob=uci_oof_probs)
    cdc = jd.cdc_val_rows(joint)[["row_id", "source", jd.TARGET]].assign(prob=cdc_val_probs)
    return pd.concat([uci, cdc], ignore_index=True)


# ---------------------------------------------------------------------------
# Voting: the 4 models' decisions -> one answer per dataset
# ---------------------------------------------------------------------------
def votes(probs, thresholds):
    """Number of models predicting diabetes. `probs` and `thresholds` are dicts keyed by model name."""
    return sum(int(probs[m] >= thresholds[m]) for m in probs)


def save_json(obj, path):
    """Write `obj` to `path` as indented JSON."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    """Read a JSON file."""
    with open(path) as f:
        return json.load(f)


def results_table(rows):
    """List of result dicts -> DataFrame indexed by model and source."""
    return pd.DataFrame(rows).set_index(["model", "source"])

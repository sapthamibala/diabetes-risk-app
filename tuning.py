"""Helpers for notebook 14: tuning and comparing the two training approaches under identical conditions.

Two "arms" are compared:
- joint:    ONE model per type, trained on UCI and CDC rows together (35 features, empty blocks filled by the
            model pipeline, `source_cdc` flag). This is the approach of notebooks 10-13.
- separate: TWO models per type, one trained only on UCI rows (UCI's own 15 features) and one trained only on CDC
            rows (CDC's own 21 features). Each dataset is predicted by its own model, so no cell is ever empty.
            This is the teammate's approach.

Everything else is identical for both arms: data split, rows, balanced weights, candidate settings, number of trials,
selection rows, threshold rule and test set.
"""
import inspect
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

import joint_data as jd
import joint_models as jm

ARMS = ["joint", "separate"]

# Features each model sees
SEPARATE_FEATURES = {"UCI": jd.SHARED + jd.SYMPTOMS, "CDC": jd.SHARED + jd.LIFESTYLE}


def arm_features(arm, source=None, with_sex=False):
    """Columns used by a model of this arm. `with_sex` reproduces the teammate's original design (sensitivity run)."""
    cols = list(jd.FEATURES) if arm == "joint" else list(SEPARATE_FEATURES[source])
    return cols + ["sex"] if with_sex else cols


# ---------------------------------------------------------------------------
# Neural network trained for a fixed number of epochs (Lecture 5: no automatic stopping)
# ---------------------------------------------------------------------------
def _supports_weights(method):
    return "sample_weight" in inspect.signature(method).parameters


class FixedEpochMLP(ClassifierMixin, BaseEstimator):
    """Average of `n_seeds` MLPs, each trained for exactly `epochs` passes over the data.

    Early stopping is switched off and the 'no improvement' rule is disabled (n_iter_no_change > epochs), so every
    network trains for the number of epochs read off the learning curves, as the Lecture 5 checklist asks.
    """

    def __init__(self, hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, activation="relu",
                 batch_size=256, epochs=30, n_seeds=5, random_state=0):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.activation = activation
        self.batch_size = batch_size
        self.epochs = epochs
        self.n_seeds = n_seeds
        self.random_state = random_state

    def _network(self, seed):
        return MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                             learning_rate_init=self.learning_rate_init, activation=self.activation,
                             batch_size=self.batch_size_, max_iter=self.epochs, early_stopping=False,
                             n_iter_no_change=self.epochs + 1, tol=0.0, random_state=seed)

    def fit(self, X, y, sample_weight=None):
        """Train `n_seeds` networks (weighted; a weighted resample on scikit-learn versions without weights)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.networks_ = []
        self.batch_size_ = min(self.batch_size, len(y))   # tiny datasets (160 UCI patients): one full batch
        native = _supports_weights(MLPClassifier.fit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)   # expected: we stop at a fixed epoch on purpose
            for i in range(self.n_seeds):
                net = self._network(self.random_state + i)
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


def learning_curve(params, train, val, features, max_epochs, seed=0):
    """Train ONE network epoch by epoch and record the weighted log loss on the training and validation rows.

    Both losses use the balanced weights, so they measure the same thing the model is trained on.
    Returns a DataFrame with columns epoch, train_loss, val_loss (and val_loss_<source> per dataset)."""
    pre = jm.scaled_pipeline(MLPClassifier())[:-1].fit(train[features])      # scaler + imputer, fitted on train only
    Xtr, Xva = pre.transform(train[features]), pre.transform(val[features])
    ytr, yva = train[jd.TARGET].to_numpy(int), val[jd.TARGET].to_numpy(int)
    wtr, wva = jd.balanced_weights(train), jd.balanced_weights(val)
    net = MLPClassifier(hidden_layer_sizes=params["hidden_layer_sizes"], alpha=params["alpha"],
                        learning_rate_init=params["learning_rate_init"], activation=params["activation"],
                        batch_size=min(params["batch_size"], len(ytr)), random_state=seed)
    native = _supports_weights(MLPClassifier.partial_fit)
    rng = np.random.default_rng(seed)
    rows = []
    for epoch in range(1, max_epochs + 1):
        if native:
            net.partial_fit(Xtr, ytr, classes=[0, 1], sample_weight=wtr)
        else:
            idx = rng.choice(len(ytr), size=len(ytr), replace=True, p=wtr / wtr.sum())
            net.partial_fit(Xtr[idx], ytr[idx], classes=[0, 1])
        p_tr, p_va = net.predict_proba(Xtr)[:, 1], net.predict_proba(Xva)[:, 1]
        row = {"epoch": epoch,
               "train_loss": log_loss(ytr, p_tr, sample_weight=wtr, labels=[0, 1]),
               "val_loss": log_loss(yva, p_va, sample_weight=wva, labels=[0, 1])}
        for s in val["source"].unique():
            m = (val["source"] == s).to_numpy()
            row[f"val_loss_{s}"] = log_loss(yva[m], p_va[m], sample_weight=wva[m], labels=[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def steady_epoch(curve, window=5):
    """Number of epochs to train: the epoch where the smoothed validation loss is lowest.
    Smoothing (rolling mean over `window` epochs) stops one lucky epoch on a small validation set from deciding."""
    smooth = curve["val_loss"].rolling(window, min_periods=1, center=True).mean()
    return int(curve.loc[smooth.idxmin(), "epoch"])


# ---------------------------------------------------------------------------
# Training and predicting for an arm
# ---------------------------------------------------------------------------
def fit_arm(arm, make_model, rows, with_sex=False):
    """joint: one model on all rows. separate: {source: model trained on that source's rows and features}."""
    if arm == "joint":
        cols = arm_features("joint", with_sex=with_sex)
        return jm.fit_weighted(make_model("joint", None), rows[cols], rows[jd.TARGET], jd.balanced_weights(rows))
    models = {}
    for source in rows["source"].unique():
        r = rows[rows["source"] == source]
        cols = arm_features("separate", source, with_sex)
        models[source] = jm.fit_weighted(make_model("separate", source), r[cols], r[jd.TARGET],
                                         jd.balanced_weights(r))
    return models


def predict_arm(arm, model, frame, with_sex=False):
    """Probabilities for every row of `frame`, in order (each row scored by its own dataset's model if separate)."""
    if arm == "joint":
        return model.predict_proba(frame[arm_features("joint", with_sex=with_sex)])[:, 1]
    out = np.full(len(frame), np.nan)
    for source, m in model.items():
        mask = (frame["source"] == source).to_numpy()
        if mask.any():
            out[mask] = m.predict_proba(frame.loc[mask, arm_features("separate", source, with_sex)])[:, 1]
    return out


def selection_predictions(arm, make_model, uci_rows, cdc_train, cdc_val, n_splits=5, with_sex=False):
    """Selection-row predictions for one setting, identical protocol for both arms:
    - UCI: 5-fold out-of-fold predictions for the 200 UCI training/validation patients.
      joint: each fold model is trained on all CDC training rows + 4/5 of UCI; separate: on 4/5 of UCI only.
    - CDC: predictions for the CDC validation rows from a model trained on the CDC training rows
      (joint: + all 200 UCI patients).
    Returns (uci_oof, cdc_val_probs, final_model)."""
    oof = np.zeros(len(uci_rows))
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=jd.RANDOM_STATE)
    for tr, te in folds.split(uci_rows, uci_rows[jd.TARGET]):
        fold_rows = pd.concat([cdc_train, uci_rows.iloc[tr]]) if arm == "joint" else uci_rows.iloc[tr]
        model = fit_arm(arm, make_model, fold_rows, with_sex)
        oof[te] = predict_arm(arm, model, uci_rows.iloc[te], with_sex)
    final = fit_arm(arm, make_model, pd.concat([cdc_train, uci_rows]), with_sex)
    return oof, predict_arm(arm, final, cdc_val, with_sex), final


def selection_auc(uci_rows, oof, cdc_val, cdc_probs):
    """Selection ROC-AUC on UCI (out-of-fold) and CDC (validation), and their mean."""
    uci = roc_auc_score(uci_rows[jd.TARGET], oof)
    cdc = roc_auc_score(cdc_val[jd.TARGET], cdc_probs)
    return {"UCI": uci, "CDC": cdc, "mean": (uci + cdc) / 2}


# ---------------------------------------------------------------------------
# Extra metrics (from the teammate's notebook): calibration
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true, prob, n_bins=10):
    """Average gap between predicted probability and observed diabetes rate, over 10 equal-width bins
    (weighted by the number of people in each bin). 0 = perfectly calibrated."""
    y_true, prob = np.asarray(y_true, float), np.asarray(prob, float)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - y_true[m].mean())
    return float(ece)


def evaluate_full(y_true, prob, threshold):
    """evaluate() plus calibration: Brier score and expected calibration error."""
    out = jm.evaluate(y_true, prob, threshold)
    y = np.asarray(y_true, float)
    p = np.asarray(prob, float)
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece"] = expected_calibration_error(y, p)
    return out


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------
def bootstrap_auc(y_by_source, probs_by_key, n_boot=1000, seed=0):
    """Paired bootstrap of test ROC-AUC.

    y_by_source:   {source: array of test labels}
    probs_by_key:  {(arm, model, source): array of test probabilities}
    In each replicate the SAME resampled patients are used for every arm and model, so differences between arms
    are paired. Returns a DataFrame with one row per replicate and one column per key."""
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in probs_by_key}
    n = {s: len(y) for s, y in y_by_source.items()}
    for b in range(n_boot):
        idx = {s: rng.integers(0, n[s], n[s]) for s in y_by_source}
        for key, p in probs_by_key.items():
            s = key[2]
            yb = y_by_source[s][idx[s]]
            out[key][b] = roc_auc_score(yb, p[idx[s]]) if 0 < yb.sum() < len(yb) else np.nan
    return pd.DataFrame(out)


def ci(values, level=0.95):
    """Percentile confidence interval of bootstrap values (NaN replicates ignored)."""
    v = np.asarray(values)
    v = v[~np.isnan(v)]
    lo, hi = np.percentile(v, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def make_logreg(C, regularisation):
    """Logistic regression with L1 or L2 regularisation, written so it works on old and new scikit-learn
    (scikit-learn 1.8 replaced `penalty="l1"` with `l1_ratio=1`)."""
    import sklearn
    from sklearn.linear_model import LogisticRegression
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    l1 = regularisation == "L1"
    if (major, minor) >= (1, 8):
        return LogisticRegression(C=C, l1_ratio=1.0 if l1 else 0.0, solver="liblinear", max_iter=2000)
    return LogisticRegression(C=C, penalty="l1" if l1 else "l2", solver="liblinear", max_iter=2000)


# ---------------------------------------------------------------------------
# Checkpoints stored as plain Python objects, so they load on any numpy / pandas version (e.g. Colab's)
# ---------------------------------------------------------------------------
def to_plain(obj):
    """Convert DataFrames, arrays and numpy scalars to plain Python objects (version-independent checkpoints)."""
    if isinstance(obj, pd.DataFrame):
        return {"__dataframe__": {"columns": list(obj.columns),
                                  "data": [obj[c].tolist() for c in obj.columns]}}      # per column: keeps dtypes
    if isinstance(obj, np.ndarray):
        return {"__array__": obj.tolist()}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(to_plain(v) for v in obj)
    if isinstance(obj, list):
        return [to_plain(v) for v in obj]
    return obj


def from_plain(obj):
    """Inverse of to_plain: rebuild DataFrames and arrays."""
    if isinstance(obj, dict):
        if set(obj) == {"__dataframe__"}:
            d = obj["__dataframe__"]
            cols = d["columns"]
            if cols and all(isinstance(c, tuple) for c in cols):
                cols = pd.MultiIndex.from_tuples(cols)
            return pd.DataFrame(dict(zip(range(len(cols)), d["data"], strict=True))).set_axis(cols, axis=1)
        if set(obj) == {"__array__"}:
            return np.asarray(obj["__array__"])
        return {k: from_plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(from_plain(v) for v in obj)
    if isinstance(obj, list):
        return [from_plain(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Rebuilding the chosen models from results/tuning_decision.json (notebook 16 and the app)
# ---------------------------------------------------------------------------
def parse_setting(value):
    """Settings are stored as text in the decision file: '(256, 128)' -> tuple, '0.1' -> float, 'None' -> None."""
    import ast
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value          # plain words such as 'relu', 'sqrt', 'L2', 'native NaN'


def make_final_model(family, settings, epochs_for=None, n_seeds=5, random_state=jd.RANDOM_STATE):
    """Return make(arm, source) for one model family with the tuned settings (same builders as notebook 14)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    p = {k: parse_setting(v) for k, v in settings.items()}
    if family == "MLP":
        def make(arm, source):
            return jm.scaled_pipeline(FixedEpochMLP(**p, epochs=epochs_for(source), n_seeds=n_seeds,
                                                    random_state=random_state))
    elif family == "LogisticRegression":
        def make(arm, source):
            return jm.scaled_pipeline(make_logreg(p["C"], p["regularisation"]))
    else:
        rf_params = {k: v for k, v in p.items() if k != "missing"}

        def make(arm, source):
            rf = RandomForestClassifier(n_jobs=-1, random_state=random_state, **rf_params)
            return Pipeline([("model", rf)]) if p["missing"] == "native NaN" else jm.tree_pipeline(rf)
    return make

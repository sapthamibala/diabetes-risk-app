"""
joint_data.py - the JOINT dataset used to train every model on both datasets together.

The UCI Early Stage dataset (symptoms) and the CDC BRFSS 2015 dataset (lifestyle and health
indicators) are stacked into ONE table with every column from both:

    shared columns    : age_group, obese               -> filled for every row (sex is stored, not modelled)
    symptom columns   : polyuria, polydipsia, ...      -> filled for UCI rows, empty (NaN) for CDC rows
    lifestyle columns : highbp, bmi, genhlth, ...      -> filled for CDC rows, empty (NaN) for UCI rows
    source_cdc        : 0 = UCI row, 1 = CDC row

Every model is trained once on this table. It is then evaluated separately on the UCI and CDC
test rows, and for a new patient it is asked twice: once with the symptom answers ("symptom view")
and once with the lifestyle answers ("lifestyle view").

The notebooks and the Streamlit app both import this file, so data is always prepared identically.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

RANDOM_STATE = 42
TARGET = "diabetes"

# Shared columns used by the models. `sex` is stored in the joint table but deliberately NOT used as a model feature:
# in the UCI hospital sample 88% of women but 58% of men were diabetic (including 3 of 5 symptom-free women), a
# sampling artefact. With sex as a feature, the models flagged every symptom-free woman as at risk (notebook 11).
SHARED = ["age_group", "obese"]
SYMPTOMS = ["polyuria", "polydipsia", "sudden_weight_loss", "weakness", "polyphagia",
            "genital_thrush", "visual_blurring", "itching", "irritability", "delayed_healing",
            "partial_paresis", "muscle_stiffness", "alopecia"]
LIFESTYLE = ["highbp", "highchol", "cholcheck", "bmi", "smoker", "stroke", "heartdiseaseorattack",
             "physactivity", "fruits", "veggies", "hvyalcoholconsump", "anyhealthcare",
             "nodocbccost", "genhlth", "menthlth", "physhlth", "diffwalk", "education", "income"]
FEATURES = SHARED + SYMPTOMS + LIFESTYLE + ["source_cdc"]

SOURCES = ["UCI", "CDC"]

# BRFSS age codes: 1 = 18-24, 2 = 25-29, ..., 12 = 75-79, 13 = 80 or older
AGE_GROUP_LABELS = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49",
                    7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74",
                    12: "75-79", 13: "80 or older"}


def age_to_group(age):
    """Age in years -> BRFSS age code (ages under 18 go to group 1)."""
    age = float(age)
    if age < 25:
        return 1
    if age >= 80:
        return 13
    return int((age - 25) // 5) + 2


# ---------------------------------------------------------------------------
# Building the joint table
# ---------------------------------------------------------------------------
def _clean_names(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    return df


def load_uci(path):
    """UCI Early Stage dataset -> joint-format rows (duplicates removed)."""
    raw = pd.read_csv(path).drop_duplicates().reset_index(drop=True)
    df = _clean_names(raw)
    yes_no = {"Yes": 1, "No": 0}
    out = pd.DataFrame({
        "row_id": [f"uci_{i}" for i in range(len(df))],
        "source": "UCI",
        "age_group": df["age"].apply(age_to_group),
        "age_years": df["age"],
        "sex": df["gender"].map({"Male": 1, "Female": 0}),
        "obese": df["obesity"].map(yes_no),
    })
    for col in SYMPTOMS:
        out[col] = df[col].map(yes_no)
    for col in LIFESTYLE:
        out[col] = np.nan
    out["source_cdc"] = 0
    out[TARGET] = df["class"].map({"Positive": 1, "Negative": 0})
    return out, raw


def load_cdc(path):
    """CDC BRFSS 2015 (binary) dataset -> joint-format rows (duplicates removed)."""
    raw = pd.read_csv(path).drop_duplicates().reset_index(drop=True).astype("int64")
    df = _clean_names(raw)
    out = pd.DataFrame({
        "row_id": [f"cdc_{i}" for i in range(len(df))],
        "source": "CDC",
        "age_group": df["age"],
        "age_years": np.nan,
        "sex": df["sex"],
        "obese": (df["bmi"] >= 30).astype(int),
    })
    for col in SYMPTOMS:
        out[col] = np.nan
    for col in LIFESTYLE:
        out[col] = df[col]
    out["source_cdc"] = 1
    out[TARGET] = df["diabetes_binary"]
    return out, raw


def _uci_split(y):
    """Teammate's UCI split: 80/20 stratified test split, then 80/20 train/validation."""
    idx = np.arange(len(y))
    train_val, test = train_test_split(idx, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    train, val = train_test_split(train_val, test_size=0.20, random_state=RANDOM_STATE,
                                  stratify=y[train_val])
    return train, val, test


def _cdc_split(raw):
    """Teammate's CDC split: group-aware, so identical answer profiles never cross splits."""
    X = raw.drop(columns=["Diabetes_binary"])
    y = raw["Diabetes_binary"].to_numpy()
    groups = pd.MultiIndex.from_frame(X).factorize()[0]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_val, test = next(sgkf.split(X, y, groups=groups))
    sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr, va = next(sgkf2.split(X.iloc[train_val], y[train_val], groups=groups[train_val]))
    return train_val[tr], train_val[va], test


def build_joint_dataset(uci_path, cdc_path):
    """Create the joint table with a 'split' column (train / val / test)."""
    uci, _ = load_uci(uci_path)
    cdc, cdc_raw = load_cdc(cdc_path)
    for df, (tr, va, te) in [(uci, _uci_split(uci[TARGET].to_numpy())), (cdc, _cdc_split(cdc_raw))]:
        df["split"] = ""
        df.loc[tr, "split"] = "train"
        df.loc[va, "split"] = "val"
        df.loc[te, "split"] = "test"
    joint = pd.concat([uci, cdc], ignore_index=True)
    assert (joint["split"] != "").all()
    return joint


def load_joint(data_dir):
    """Load the saved joint table (created once by notebook 10). Always use this in later notebooks."""
    return pd.read_csv(os.path.join(data_dir, "joint_dataset.csv"))


# ---------------------------------------------------------------------------
# Helpers for modelling
# ---------------------------------------------------------------------------
def X_y(df):
    """Model features and target of a joint-format frame."""
    return df[FEATURES], df[TARGET].astype(int)


def part(joint, split, source=None):
    """Rows of one split ('train', 'val' or 'test'), optionally of one source only."""
    d = joint[joint["split"] == split]
    if source is not None:
        d = d[d["source"] == source]
    return d


def fit_rows(joint):
    """Rows used to train the final models: CDC training rows + ALL 200 UCI training/validation rows.
    UCI's 40-row validation set is too small to choose thresholds on its own, so UCI uses 5-fold
    out-of-fold predictions instead (see uci_cv_rows), and the final model may learn from all 200."""
    return joint[(joint["split"] == "train") | ((joint["source"] == "UCI") & (joint["split"] == "val"))]


def uci_cv_rows(joint):
    """The 200 UCI rows used for 5-fold out-of-fold predictions (thresholds, blend weights, tuning)."""
    return joint[(joint["source"] == "UCI") & (joint["split"] != "test")].reset_index(drop=True)


def cdc_val_rows(joint):
    """The CDC validation rows (36,717) used for CDC thresholds, blend weights and tuning."""
    return joint[(joint["source"] == "CDC") & (joint["split"] == "val")]


def balanced_weights(df):
    """Equal total weight for each (dataset, class) cell: UCI-no, UCI-yes, CDC-no, CDC-yes.
    Without this, CDC rows (about 900 times more) and the 'no diabetes' class would dominate."""
    cells = df["source"].astype(str) + "_" + df[TARGET].astype(str)
    counts = cells.value_counts()
    return (len(df) / (len(counts) * cells.map(counts))).to_numpy()


# ---------------------------------------------------------------------------
# One patient -> two views
# ---------------------------------------------------------------------------
def patient_views(answers):
    """Turn one patient's questionnaire answers into the two rows the joint models score.

    answers: dict with 'age' (years), 'bmi', every SYMPTOMS item (0/1)
    and every LIFESTYLE item. Obesity is derived from BMI (>= 30), exactly as for CDC rows.
    Returns a DataFrame with two rows, indexed 'symptom view' and 'lifestyle view'.
    """
    shared = {"age_group": age_to_group(answers["age"]), "obese": int(float(answers["bmi"]) >= 30)}
    symptom_row = {**shared, **{c: float(answers[c]) for c in SYMPTOMS},
                   **{c: np.nan for c in LIFESTYLE}, "source_cdc": 0}
    lifestyle_row = {**shared, **{c: np.nan for c in SYMPTOMS},
                     **{c: float(answers[c]) for c in LIFESTYLE}, "source_cdc": 1}
    return pd.DataFrame([symptom_row, lifestyle_row], index=["symptom view", "lifestyle view"])[FEATURES]


VIEW_SOURCE = {"symptom view": "UCI", "lifestyle view": "CDC"}


def combine_results(uci_positive, cdc_positive):
    """Final screening rule combining the two dataset results into one answer."""
    if uci_positive and cdc_positive:
        return "High risk"
    if uci_positive or cdc_positive:
        return "Moderate risk"
    return "Low risk"

"""
screening.py - prediction logic of the Streamlit app (kept separate from the screen layout so it can be tested).

The app uses ONE model: the best of the four final models (MLP, TabPFN, Hybrid 1, Hybrid 2), chosen in notebook 16
on the selection rows (never the test rows) and stored in models/final/app_config.json as "app_model".

For one patient:
  1. The answers are checked (validate_answers). Invalid answers are rejected with clear messages.
  2. The answers become two rows (joint_data.patient_views):
       symptom view   -> scored like a UCI patient
       lifestyle view -> scored like a CDC respondent
  3. The app model gives a probability of diabetes for each view. A view is positive when the probability reaches
     that model's threshold for that dataset (chosen on the selection rows in notebook 14).
  4. joint_data.combine_results turns the two dataset results into one final answer (Low / Moderate / High).
  5. overall_probability gives one overall probability of diabetes: the average of the two dataset probabilities
     (both datasets count equally, as in training). Like the Low / Moderate / High rule, it cannot be tested on
     held-out data, because no patient appears in both datasets: it is a transparent combination rule.

If the app model needs TabPFN and TabPFN cannot be loaded (not installed, no licence token, no internet for the
weights), the app switches to the FALLBACK model ("fallback_model": the best model that does not need TabPFN) and
says so on screen.
"""

import math
import os

import joblib
import pandas as pd

import joint_data as jd
import joint_models as jm
import tuning as tu

LABELS = {"MLP": "Neural network (MLP)", "TabPFN": "Pre-trained TabPFN",
          "Hybrid1_LR_TabPFN": "Hybrid 1: Logistic regression + TabPFN",
          "Hybrid2_RF_TabPFN": "Hybrid 2: Random Forest + TabPFN",
          "LogisticRegression": "Logistic regression", "RandomForest": "Random Forest"}

# Used only if app_config.json was written by an older notebook 16 without these keys.
DEFAULT_APP_MODEL = "Hybrid2_RF_TabPFN"
DEFAULT_FALLBACK_MODEL = "RandomForest"

# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------
NUMERIC_LIMITS = {          # name: (lowest, highest, whole number only?, label for messages)
    "age": (18, 100, True, "Age"),
    "bmi": (12.0, 80.0, False, "BMI"),
    "genhlth": (1, 5, True, "General health"),
    "menthlth": (0, 30, True, "Days of poor mental health"),
    "physhlth": (0, 30, True, "Days of poor physical health"),
    "education": (1, 6, True, "Education level"),
    "income": (1, 8, True, "Income level"),
}
BINARY_ANSWERS = jd.SYMPTOMS + [c for c in jd.LIFESTYLE if c not in NUMERIC_LIMITS]
HEIGHT_CM = (100.0, 250.0)
WEIGHT_KG = (25.0, 300.0)


class InvalidAnswers(ValueError):
    """Raised when the questionnaire answers cannot be scored; .errors lists every problem in plain words."""

    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def validate_answers(answers):
    """Return a list of problems with the answers (empty list = all fine)."""
    if not isinstance(answers, dict):
        return ["The answers must be a dictionary of question -> answer."]
    errors = []
    for key, (low, high, whole, label) in NUMERIC_LIMITS.items():
        if key not in answers or answers[key] is None or answers[key] == "":
            errors.append(f"{label} is missing.")
            continue
        x = _number(answers[key])
        if x is None:
            errors.append(f"{label} must be a number (got {answers[key]!r}).")
        elif not low <= x <= high:
            errors.append(f"{label} must be between {low} and {high} (got {answers[key]}).")
        elif whole and x != int(x):
            errors.append(f"{label} must be a whole number (got {answers[key]}).")
    for key in BINARY_ANSWERS:
        if key not in answers or answers[key] is None:
            errors.append(f"The answer to '{key}' is missing.")
        elif _number(answers[key]) not in (0.0, 1.0):
            errors.append(f"The answer to '{key}' must be yes (1) or no (0) (got {answers[key]!r}).")
    return errors


def unusual_values(answers):
    """Valid but unusual answers worth double-checking (the result is still given)."""
    notes = []
    bmi = _number(answers.get("bmi"))
    if bmi is not None and (bmi < 16 or bmi > 50):
        notes.append(f"A BMI of {bmi:.1f} is unusual. Please check your height and weight or BMI.")
    age = _number(answers.get("age"))
    if age is not None and age > 90:
        notes.append("The training data includes very few people over 90, so the result is less certain.")
    if all(_number(answers.get(s)) == 1 for s in jd.SYMPTOMS):
        notes.append("You ticked every symptom. If that is not right, please review your answers.")
    return notes


def bmi_from_height_weight(height_cm, weight_kg):
    """BMI = weight (kg) / height (m)^2, with checks for impossible values."""
    h, w = _number(height_cm), _number(weight_kg)
    if h is None or not HEIGHT_CM[0] <= h <= HEIGHT_CM[1]:
        raise InvalidAnswers([f"Height must be between {HEIGHT_CM[0]:.0f} and {HEIGHT_CM[1]:.0f} cm."])
    if w is None or not WEIGHT_KG[0] <= w <= WEIGHT_KG[1]:
        raise InvalidAnswers([f"Weight must be between {WEIGHT_KG[0]:.0f} and {WEIGHT_KG[1]:.0f} kg."])
    return round(w / (h / 100) ** 2, 1)


# ---------------------------------------------------------------------------
# Which model, and what it needs
# ---------------------------------------------------------------------------
def needs_tabpfn(name, cfg):
    """TabPFN itself and the hybrids (which blend TabPFN with another model) need TabPFN."""
    return name == "TabPFN" or name in cfg.get("hybrid_partners", {})


def required_files(name, cfg):
    """The scikit-learn model families whose saved files `name` needs (TabPFN is rebuilt separately)."""
    if name == "TabPFN":
        return []
    if name in cfg.get("hybrid_partners", {}):
        return [cfg["hybrid_partners"][name]]
    return [name]


def app_model(cfg):
    """Name of the main app model (default if an older app_config.json lacks the key)."""
    return cfg.get("app_model", DEFAULT_APP_MODEL)


def fallback_model(cfg):
    """Name of the fallback model used when TabPFN cannot be loaded."""
    return cfg.get("fallback_model", DEFAULT_FALLBACK_MODEL)


# ---------------------------------------------------------------------------
# Loading the model
# ---------------------------------------------------------------------------
def final_dir(models_dir):
    """Folder holding the final model files and app_config.json."""
    return os.path.join(models_dir, "final")


def load_config(models_dir):
    """Read app_config.json and check that the app and fallback models are usable."""
    path = os.path.join(final_dir(models_dir), "app_config.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run notebook 16 (Final models for the app) first.")
    cfg = jm.load_json(path)
    for key, name in [("app_model", app_model(cfg)), ("fallback_model", fallback_model(cfg))]:
        if name not in cfg["thresholds"]:
            raise ValueError(f"app_config.json: {key} '{name}' has no thresholds. Re-run notebook 16.")
    if needs_tabpfn(fallback_model(cfg), cfg):
        raise ValueError("app_config.json: the fallback model must not need TabPFN. Re-run notebook 16.")
    return cfg


def build_tabpfn(cfg, models_dir):
    """Rebuild TabPFN from its saved context rows. joint: one model; separate: {"UCI": model, "CDC": model}."""
    from tabpfn import TabPFNClassifier    # imported here so the app still starts without TabPFN
    tab = cfg["tabpfn"]
    fitted = {}
    for key, name in tab["context_files"].items():
        context = pd.read_csv(os.path.join(final_dir(models_dir), name))
        cols = [c for c in context.columns if c != jd.TARGET]
        model = TabPFNClassifier(device="cpu", n_estimators=tab["n_estimators"], random_state=tab["random_state"])
        fitted[key] = model.fit(context[cols], context[jd.TARGET])
    return fitted["joint"] if cfg["approach"] == "joint" else fitted


def _load_files(names, cfg, models_dir):
    return {f: joblib.load(os.path.join(final_dir(models_dir), cfg["model_files"][f])) for f in names}


def load_bundle(models_dir, use_tabpfn=True):
    """Everything the app needs: only the files of the one model in use.
    Falls back to the fallback model (with the reason) if the app model needs TabPFN and TabPFN cannot be loaded."""
    cfg = load_config(models_dir)
    name, error, models = app_model(cfg), None, {}
    if needs_tabpfn(name, cfg):
        if use_tabpfn:
            try:
                models["TabPFN"] = build_tabpfn(cfg, models_dir)
            except Exception as err:          # TabPFN not installed, no licence token, no internet for the weights...
                error = f"{type(err).__name__}: {err}"
        else:
            error = "TabPFN switched off."
    mode = "main"
    if error is not None:
        name, mode, models = fallback_model(cfg), "fallback", {}
    models.update(_load_files(required_files(name, cfg), cfg, models_dir))
    return {"models": models, "config": cfg, "approach": cfg["approach"], "model": name, "mode": mode,
            "main_model": app_model(cfg), "tabpfn_error": error}


# ---------------------------------------------------------------------------
# Scoring one patient
# ---------------------------------------------------------------------------
def model_scores(views, bundle):
    """Probability of diabetes from the bundle's model for each view (Series indexed like `views`)."""
    approach, cfg, models, name = bundle["approach"], bundle["config"], bundle["models"], bundle["model"]
    if name in cfg.get("hybrid_partners", {}):
        partner, w = cfg["hybrid_partners"][name], cfg["blend_weights"][name]
        p = (w * tu.predict_arm(approach, models[partner], views)
             + (1 - w) * tu.predict_arm(approach, models["TabPFN"], views))
    else:
        p = tu.predict_arm(approach, models[name], views)
    return pd.Series(p, index=views.index, dtype=float)


def overall_probability(p_symptoms, p_lifestyle):
    """One overall probability of diabetes: the average of the symptom-based and lifestyle-based probabilities.
    Equal weights, because the models were trained with equal total weight for each dataset."""
    return (float(p_symptoms) + float(p_lifestyle)) / 2


def score_patient(answers, bundle):
    """Full result for one patient: one result per dataset and the final answer.
    Raises InvalidAnswers if the answers cannot be scored."""
    errors = validate_answers(answers)
    if errors:
        raise InvalidAnswers(errors)
    cfg, name = bundle["config"], bundle["model"]
    views = jd.patient_views(answers)
    views["source"] = [jd.VIEW_SOURCE[v] for v in views.index]
    scores = model_scores(views, bundle)
    datasets = {}
    for view, source in jd.VIEW_SOURCE.items():
        prob, threshold = float(scores[view]), float(cfg["thresholds"][name][source])
        datasets[source] = {"view": view, "probability": prob, "threshold": threshold, "positive": prob >= threshold}
    final = jd.combine_results(datasets["UCI"]["positive"], datasets["CDC"]["positive"])
    overall = overall_probability(datasets["UCI"]["probability"], datasets["CDC"]["probability"])
    age_group = jd.age_to_group(answers["age"])
    used = {"age": int(float(answers["age"])), "age_group": jd.AGE_GROUP_LABELS[age_group],
            "bmi": round(float(answers["bmi"]), 1), "obese": float(answers["bmi"]) >= 30,
            "symptoms_ticked": int(sum(float(answers[s]) for s in jd.SYMPTOMS))}
    return {"datasets": datasets, "final": final, "overall_probability": overall,
            "model": name, "model_label": LABELS[name],
            "mode": bundle["mode"], "approach": bundle["approach"], "notes": unusual_values(answers),
            "inputs_used": used}

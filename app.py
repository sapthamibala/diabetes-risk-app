"""
Diabetes Risk Screening - Streamlit app

One questionnaire -> two dataset-based results (symptoms / lifestyle) -> one final answer.
One model: the best of the four final models, chosen on the selection rows in notebook 16
(models/final/app_config.json -> "app_model"). If that model needs TabPFN and TabPFN cannot be loaded, the app
uses the fallback model ("fallback_model") and says so.

Run:  streamlit run app.py
"""

import contextlib
import os

import pandas as pd
import streamlit as st

import screening

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
RESULTS_DIR = os.path.join(HERE, "results")

st.set_page_config(page_title="Diabetes Risk Screening", page_icon="🩺", layout="wide")

DISCLAIMER = ("**Research prototype, not a medical diagnosis.** Results are estimates from a machine-learning model "
              "trained on two public datasets. If you are worried about diabetes, please talk to a doctor or "
              "pharmacist. Nothing you enter is stored.")

SYMPTOM_QUESTIONS = {
    "polyuria": "Urinating much more often than usual (polyuria)",
    "polydipsia": "Unusually strong or constant thirst (polydipsia)",
    "sudden_weight_loss": "Sudden, unexplained weight loss",
    "weakness": "General weakness or tiredness",
    "polyphagia": "Unusually strong hunger (polyphagia)",
    "genital_thrush": "Genital thrush (yeast infection)",
    "visual_blurring": "Blurred vision",
    "itching": "Persistent itching",
    "irritability": "Irritability",
    "delayed_healing": "Cuts or wounds healing slowly",
    "partial_paresis": "Partial muscle weakness or loss of movement",
    "muscle_stiffness": "Muscle stiffness",
    "alopecia": "Hair loss (alopecia)",
}
# (question, default answer) - defaults reflect a typical adult, not "No" to everything
LIFESTYLE_YES_NO = {
    "highbp": ("Have you been told you have high blood pressure?", "No"),
    "highchol": ("Have you been told you have high cholesterol?", "No"),
    "cholcheck": ("Cholesterol checked in the past 5 years?", "Yes"),
    "smoker": ("Smoked at least 100 cigarettes in your life?", "No"),
    "stroke": ("Ever had a stroke?", "No"),
    "heartdiseaseorattack": ("Coronary heart disease or heart attack?", "No"),
    "physactivity": ("Physical activity or exercise in the past 30 days (not job-related)?", "Yes"),
    "fruits": ("Eat fruit at least once a day?", "Yes"),
    "veggies": ("Eat vegetables at least once a day?", "Yes"),
    "hvyalcoholconsump": ("Heavy drinking? (men > 14, women > 7 drinks per week)", "No"),
    "anyhealthcare": ("Have any kind of health-care coverage?", "Yes"),
    "nodocbccost": ("In the past year, needed a doctor but could not afford it?", "No"),
    "diffwalk": ("Serious difficulty walking or climbing stairs?", "No"),
}
GENHLTH = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
EDUCATION = {1: "Never attended school / kindergarten only", 2: "Grades 1-8", 3: "Grades 9-11",
             4: "Grade 12 or GED", 5: "College 1-3 years", 6: "College 4 years or more"}
INCOME = {1: "Less than $10,000", 2: "$10,000-$14,999", 3: "$15,000-$19,999", 4: "$20,000-$24,999",
          5: "$25,000-$34,999", 6: "$35,000-$49,999", 7: "$50,000-$74,999", 8: "$75,000 or more"}
RISK_STYLE = {"Low risk": ("success", "🟢"), "Moderate risk": ("warning", "🟡"), "High risk": ("error", "🔴")}
RISK_TEXT = {
    "Low risk": "Neither your symptoms nor your health and lifestyle answers indicate diabetes.",
    "Moderate risk": "One of the two results indicates possible diabetes. Consider discussing a blood test "
                     "(for example HbA1c) with your doctor.",
    "High risk": "Both your symptoms and your health and lifestyle answers indicate possible diabetes. A medical "
                 "check with a blood test is recommended.",
}
APPROACH_TEXT = {
    "joint": "The model was trained once on both datasets together (joint training).",
    "separate": "The model has two versions: one trained on the UCI data and one on the CDC data (separate training).",
}
METRIC_NAMES = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall (diabetes cases caught)",
                "precision": "Precision", "specificity": "Specificity", "f1": "F1", "accuracy": "Accuracy"}


@st.cache_resource(show_spinner="Loading the model (TabPFN may take up to a minute the first time)...")
def load_model():
    """Load the app model once per server (cached); passes the TabPFN token on from the environment or secrets."""
    token = os.environ.get("TABPFN_TOKEN")
    with contextlib.suppress(Exception):          # no secrets file: fine, the environment variable is used
        token = token or st.secrets.get("TABPFN_TOKEN")
    if token:
        os.environ["TABPFN_TOKEN"] = token
        os.environ["TABPFN_NO_BROWSER"] = "1"
    return screening.load_bundle(MODELS_DIR)


def yes_no(label, default, key):
    """A horizontal No/Yes question; returns 1 for Yes and 0 for No."""
    choice = st.radio(label, ["No", "Yes"], index=["No", "Yes"].index(default), horizontal=True, key=key)
    return 1 if choice == "Yes" else 0


def fallback_notice(bundle):
    """Explain on screen when the fallback model is used instead of the main model."""
    if bundle["mode"] == "fallback":
        main = screening.LABELS[bundle["main_model"]]
        st.info(f"**Fallback model in use:** the main model ({main}) needs TabPFN, which is not available on this "
                f"server, so results come from the **{screening.LABELS[bundle['model']]}** (the best model that "
                "does not need TabPFN). "
                + (f"Reason: {bundle['tabpfn_error']}" if bundle.get("tabpfn_error") else ""))


def show_dataset_result(d, title, uses):
    """One dataset result: probability, progress bar, cut-off and outcome."""
    st.subheader(title)
    st.caption(f"Uses your {uses}.")
    st.metric("Predicted probability of diabetes", f"{d['probability']:.1%}",
              help="The model's estimated probability for this part of your answers. See 'How is the result "
                   "decided?' below for how to read it.")
    st.progress(min(max(d["probability"], 0.0), 1.0))
    st.caption(f"Cut-off for this result: **{d['threshold']:.0%}**")
    if d["positive"]:
        st.error(f"**Indicates possible diabetes**: {d['probability']:.1%} is at or above the "
                 f"{d['threshold']:.0%} cut-off.")
    else:
        st.success(f"**Does not indicate diabetes**: {d['probability']:.1%} is below the {d['threshold']:.0%} cut-off.")


def show_summary(result):
    """One compact table: both probabilities, both results and the overall risk level."""
    rows = []
    for source, label in [("UCI", "Symptom-based"), ("CDC", "Lifestyle-based")]:
        d = result["datasets"][source]
        rows.append({"Result": label, "Probability of diabetes": f"{d['probability']:.1%}",
                     "Cut-off": f"{d['threshold']:.0%}",
                     "Outcome": "Possible diabetes" if d["positive"] else "No indication"})
    rows.append({"Result": "Overall (average of the two)",
                 "Probability of diabetes": f"{result['overall_probability']:.1%}", "Cut-off": "",
                 "Outcome": result["final"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    u = result["inputs_used"]
    st.caption(f"Values used: age **{u['age']}** (age group {u['age_group']}), BMI **{u['bmi']}** "
               f"({'obese' if u['obese'] else 'not obese'}), **{u['symptoms_ticked']}** of 13 symptoms ticked.")


# ---------------------------------------------------------------------------
# Page: risk check
# ---------------------------------------------------------------------------
def page_risk_check(bundle):
    """The questionnaire page: collects the answers, scores them and shows the result."""
    st.title("🩺 Diabetes Risk Screening")
    st.caption("One questionnaire → a symptom-based result and a lifestyle-based result → one overall answer.")
    st.warning(DISCLAIMER)
    fallback_notice(bundle)

    st.subheader("1 · About you")
    bmi_method = st.radio("Body mass index (BMI)", ["Calculate it from my height and weight", "I know my BMI"],
                          horizontal=True, help="BMI = weight (kg) ÷ height (m)². 30 or more counts as obese.")
    with st.form("questionnaire"):
        c1, c2, c3 = st.columns(3)
        # No min_value/max_value on purpose: Streamlit would silently keep the last valid value when an
        # out-of-range number is typed. The app's own checks reject it with a clear message instead.
        age = c1.number_input("Age (years)", value=45, step=1, help="For adults aged 18 to 100.")
        if bmi_method == "I know my BMI":
            bmi_input = {"bmi": c2.number_input("BMI", value=26.0, step=0.1, format="%.1f",
                                                help="Between 12 and 80.")}
        else:
            bmi_input = {"height": c2.number_input("Height (cm)", value=170.0, step=1.0, format="%.0f",
                                                   help="Between 100 and 250 cm."),
                         "weight": c3.number_input("Weight (kg)", value=75.0, step=0.5, format="%.1f",
                                                   help="Between 25 and 300 kg.")}
        st.caption("We do not ask for your sex: it is deliberately not used by the model (see the About page).")

        st.subheader("2 · Symptoms")
        st.caption("Tick any symptom you currently have. "
                   "These questions come from the UCI Early Stage Diabetes dataset.")
        answers = {"age": age}
        cols = st.columns(2)
        for i, (key, question) in enumerate(SYMPTOM_QUESTIONS.items()):
            answers[key] = int(cols[i % 2].checkbox(question, key=f"sym_{key}"))

        st.subheader("3 · Health and lifestyle")
        st.caption("These questions come from the CDC's BRFSS 2015 health survey.")
        cols = st.columns(2)
        for i, (key, (question, default)) in enumerate(LIFESTYLE_YES_NO.items()):
            with cols[i % 2]:
                answers[key] = yes_no(question, default, f"life_{key}")
        c1, c2 = st.columns(2)
        answers["genhlth"] = c1.select_slider("Your general health", options=list(GENHLTH), value=3,
                                              format_func=GENHLTH.get)
        answers["menthlth"] = c1.slider("Days of poor mental health in the past 30 days", 0, 30, 2)
        answers["physhlth"] = c1.slider("Days of poor physical health in the past 30 days", 0, 30, 2)
        answers["education"] = c2.selectbox("Highest education", list(EDUCATION), index=4, format_func=EDUCATION.get)
        answers["income"] = c2.selectbox("Household income per year", list(INCOME), index=5, format_func=INCOME.get)
        submitted = st.form_submit_button("Check my risk", type="primary")

    if not submitted:
        return

    try:
        if "bmi" in bmi_input:
            answers["bmi"] = bmi_input["bmi"]
        else:
            answers["bmi"] = screening.bmi_from_height_weight(bmi_input["height"], bmi_input["weight"])
        with st.spinner("Calculating your result..."):
            result = screening.score_patient(answers, bundle)
    except screening.InvalidAnswers as err:
        st.error("Please correct these answers and try again:\n\n" + "\n".join(f"- {e}" for e in err.errors))
        return
    except Exception as err:   # anything unexpected: explain, don't crash
        st.error("Sorry, something went wrong while calculating your result. Please try again; if it keeps "
                 "happening, tell the project team what you entered.")
        with st.expander("Technical details (for the project team)"):
            st.exception(err)
        return

    for note in result["notes"]:
        st.warning(note)

    # --- One final answer ---------------------------------------------------
    style, icon = RISK_STYLE[result["final"]]
    st.divider()
    st.header(f"{icon} Overall risk level: {result['final']}")
    c1, c2 = st.columns(2)
    c1.metric("Overall probability of diabetes", f"{result['overall_probability']:.1%}",
              help="The average of your symptom-based and lifestyle-based probabilities (both count equally).")
    c2.metric("Overall risk level", result["final"],
              help="Low: neither result reaches its cut-off. Moderate: one does. High: both do.")
    st.progress(min(max(result["overall_probability"], 0.0), 1.0))
    getattr(st, style)(RISK_TEXT[result["final"]])
    show_summary(result)

    # --- Two dataset results ------------------------------------------------
    col_uci, col_cdc = st.columns(2)
    with col_uci:
        show_dataset_result(result["datasets"]["UCI"], "Symptom-based result", "symptom answers")
    with col_cdc:
        show_dataset_result(result["datasets"]["CDC"], "Lifestyle-based result", "health and lifestyle answers")
    st.caption(f"Model: **{result['model_label']}**.")

    with st.expander("How is the result decided?"):
        st.markdown(
            f"- **One model** ({result['model_label']}) scores your answers twice: once as a symptom record (like "
            "the UCI hospital data) and once as a health-survey record (like the CDC data).\n"
            "- **Each result** compares the predicted probability with a cut-off for that dataset, chosen on "
            "validation data to balance catching diabetes cases against false alarms (best F1). The cut-offs differ "
            "because diabetes affects 69% of UCI patients but 15% of CDC respondents.\n"
            "- **How to read the probability:** it is the model's estimate for people with answers like yours in the "
            "training data. The model learned from both datasets with equal weight for people with and without "
            "diabetes, so the probability is best read **relative to the cut-off** (how far above or below it you "
            "are), not as an exact personal chance. A higher probability always means a higher estimated risk.\n"
            f"- **Training:** {APPROACH_TEXT[bundle['approach']]}\n"
            "- **Overall risk level:** neither result positive → Low; one positive → Moderate; both positive → High.\n"
            "- **Overall probability:** the average of the symptom-based and lifestyle-based probabilities, with "
            "equal weight because the model learned equally from both datasets. The risk level comes from the "
            "cut-offs, so a person can have a Moderate risk level with an overall probability below 50% (for "
            "example, a high symptom-based probability and a low lifestyle-based one).\n"
            "- The two dataset results were each tested on held-out data. The overall probability and risk level "
            "could not be, because no patient appears in both datasets; they are transparent combination rules.")


# ---------------------------------------------------------------------------
# Page: model results
# ---------------------------------------------------------------------------
def page_results(bundle):
    """Test-set results of the app model, and why it was chosen."""
    st.title("📊 Model results")
    cfg, name = bundle["config"], bundle["model"]
    st.write(f"Test-set results of the model this app uses: **{screening.LABELS[name]}**. "
             f"{APPROACH_TEXT[bundle['approach']]} Each dataset is scored separately; the test patients were never "
             "used for training, tuning or choosing the model.")
    fallback_notice(bundle)
    path = os.path.join(RESULTS_DIR, cfg.get("results_file", ""))
    if not os.path.isfile(path):
        st.info("Run notebook 16 to create the results file.")
        return
    results = pd.read_csv(path)
    metrics = [m for m in METRIC_NAMES if m in results.columns]
    mine = results[results.model == name].set_index("source")
    for source, label, patients in [("UCI", "UCI Early Stage Diabetes (symptoms)", "51 patients"),
                                    ("CDC", "CDC BRFSS 2015 (lifestyle)", "45,895 respondents")]:
        if source not in mine.index:
            continue
        st.subheader(f"{label}: test set of {patients}")
        cols = st.columns(4)
        for col, m in zip(cols, ["roc_auc", "recall", "precision", "f1"], strict=True):
            col.metric(METRIC_NAMES[m], f"{mine.loc[source, m]:.3f}")
    st.caption("ROC-AUC: how well the model ranks people with diabetes above people without "
               "(0.5 = chance, 1 = perfect). Recall: share of people with diabetes the model flags. "
               "Precision: share of flagged people who have diabetes.")

    with st.expander("Why this model? (all models compared)"):
        sel = cfg.get("app_model_selection_auc")
        if sel:
            table = pd.DataFrame({"model": [screening.LABELS.get(m, m) for m in sel],
                                  "mean selection ROC-AUC (UCI + CDC)": list(sel.values())})
            st.write("The app model is the best of the four final models (neural network, TabPFN, Hybrid 1, Hybrid 2) "
                     "on the **selection rows** (validation data), not on the test set.")
            st.dataframe(table.sort_values("mean selection ROC-AUC (UCI + CDC)", ascending=False).round(4),
                         hide_index=True, width="stretch")
        st.write("Test results of every model:")
        for source in ["UCI", "CDC"]:
            st.markdown(f"**{source}**")
            st.dataframe(results[results.source == source].set_index("model")[metrics].round(3),
                         width="stretch")
        st.caption("ROC-AUC is not shown for the vote rows: a vote count is not a probability.")


def page_about(bundle):
    """Data, models, limitations and the fairness decision on sex."""
    st.title("ℹ️ About this app")
    st.markdown(
        "This app is the front end of our Data Science Professional Team Project.\n\n"
        "**Data:** the UCI Early Stage Diabetes Risk Prediction dataset (520 patients at Sylhet Diabetes Hospital, "
        "Bangladesh; 251 after removing duplicates) and the CDC BRFSS 2015 Diabetes Health Indicators dataset "
        "(253,680 US survey responses; 229,474 after removing duplicates).\n\n"
        "**Models:** we built four models: a neural network (an average of 5 MLPs), the pre-trained TabPFN "
        "foundation model, Hybrid 1 (logistic regression + TabPFN) and Hybrid 2 (Random Forest + TabPFN), all tuned "
        "on validation data. The app uses the best of them on validation data: "
        f"**{screening.LABELS[bundle['main_model']]}**. "
        + APPROACH_TEXT[bundle["approach"]] + "\n\n"
        "**Limitations:** the two datasets describe different populations (hospital patients in Bangladesh; US adults) "
        "and different outcomes (early-stage diabetes assessed in hospital; self-reported diagnosed diabetes). The "
        "model shares only age and obesity across the datasets, so most of what it learns is specific to one dataset. "
        "Results may not apply to other populations.\n\n"
        "**Why sex is not used:** in the UCI hospital sample, 88% of women but 58% of men were diabetic, including "
        "most women who reported no symptoms. This reflects who attended the hospital, not biology. When sex was used, "
        "every symptom-free woman was flagged as at risk, so we removed it: the app gives women and men identical "
        "results and does not ask for this information.")
    st.info(DISCLAIMER)


try:
    bundle = load_model()
except FileNotFoundError as err:
    st.error(f"The app cannot start: the final model files are missing. {err}")
    st.stop()
except Exception as err:
    st.error("The app cannot start because the model could not be loaded. Check that `pip install -r "
             "requirements.txt` was run, so the scikit-learn version matches the one that saved the models.")
    st.exception(err)
    st.stop()

PAGES = {"Risk check": lambda: page_risk_check(bundle), "Model results": lambda: page_results(bundle),
         "About": lambda: page_about(bundle)}
choice = st.sidebar.radio("Go to", list(PAGES))
st.sidebar.caption(f"Model: **{screening.LABELS[bundle['model']]}**"
                   + (" (fallback)" if bundle["mode"] == "fallback" else "")
                   + f"  \nTraining approach: **{bundle['approach']}**")
PAGES[choice]()

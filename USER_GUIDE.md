# Diabetes Risk Screening App: User Guide

## Who this app is for
**Target user:** an adult (18 or over) who wants a quick, private check of their risk of diabetes before deciding
whether to see a doctor or pharmacist. No medical knowledge is needed, and it takes about 3 minutes.

**This is a research prototype, not a medical diagnosis.** It cannot tell you whether you have diabetes. Only a blood
test (for example HbA1c or fasting glucose) can do that.

## How to open the app
- **Online:** open the link your project team gave you. Nothing to install.
- **On your own computer** (Python 3.10 or newer):
  ```
  pip install -r requirements.txt
  streamlit run app.py
  ```
  The app opens in your web browser at `http://localhost:8501`.

The first start can take up to a minute while the models load.

## Using the app
The app has three pages (menu on the left): **Risk check**, **Model results** and **About**.

### 1. About you
- **Age:** 18 to 100.
- **BMI (body mass index):** choose **"Calculate it from my height and weight"** (height in cm, weight in kg) or, if
  you know it, **"I know my BMI"**. A BMI of 30 or more counts as obese.
- The app does **not** ask for your sex. This is deliberate (see the About page).

### 2. Symptoms
Tick any symptom you **currently** have, for example frequent urination or unusual thirst. Leave the others unticked.

### 3. Health and lifestyle
Yes/no questions about blood pressure, cholesterol, smoking, exercise and diet, plus your general health, days of poor
physical or mental health in the past month, education and income. The defaults describe a typical adult: change any
that don't apply to you.

Press **Check my risk**.

## Reading your result
**Overall result:**

| Result | Meaning |
|---|---|
| 🟢 **Low risk** | Neither your symptoms nor your health and lifestyle answers indicate diabetes. |
| 🟡 **Moderate risk** | One of the two indicates possible diabetes. Consider asking your doctor about a blood test. |
| 🔴 **High risk** | Both indicate possible diabetes. A medical check with a blood test is recommended. |

**Two results underneath:**
- **Symptom-based result:** from your symptom answers (models trained on the UCI Early Stage Diabetes dataset).
- **Lifestyle-based result:** from your health and lifestyle answers (models trained on the CDC BRFSS 2015 survey).

Each result shows how many of the 4 models (neural network, TabPFN, Hybrid 1, Hybrid 2) indicate diabetes, and how
many are needed. The table lists each model's probability and its threshold.

## Messages you may see
| Message | What to do |
|---|---|
| *"Please correct these answers and try again"* | One answer is outside the allowed range (for example a height of 20 cm). Fix it and press **Check my risk** again. |
| *"A BMI of … is unusual"* | Your answers are accepted, but check your height and weight. |
| *"You ticked every symptom"* | Check that this is right. |
| *"Reduced mode"* | The TabPFN model could not be loaded on this server, so the app uses 3 models (2 of 3 must agree). Results are still valid but less accurate. |
| *"The app cannot start"* | The model files are missing. Tell the project team. |

## Privacy
Nothing you enter is stored or sent anywhere: answers exist only while the page is open.

## Limitations
- The models learned from hospital patients in Bangladesh (UCI) and US survey respondents (CDC). Results may be less
  accurate for other groups.
- Very few people over 90 are in the training data.
- The overall rule (Low / Moderate / High) combines two results that could not be tested together, because no person
  appears in both datasets.

## Accuracy (on test patients the models never saw)
See the **Model results** page. The best models rank diabetic patients above non-diabetic ones about 95% of the time
for the symptom-based result (UCI) and about 81% for the lifestyle-based result (CDC).

## Problems or questions
Contact the project team: [team email / names].

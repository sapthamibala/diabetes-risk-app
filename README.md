# Diabetes Risk Prediction: Joint Models and Streamlit App (final pipeline)

Every model is trained **once on both datasets together** (UCI Early Stage Diabetes + CDC BRFSS 2015),
evaluated **separately** on each dataset's test rows, and used in **one app** that gives one patient
two dataset-based results and one final answer. The app uses **one model**: the best of the four on the
selection (validation) rows, chosen in notebook 16.

## The four models

| Requirement | Model | Notebook |
|---|---|---|
| Neural network | Seed-averaged MLP (5 networks averaged) | 11 |
| Pre-trained model | TabPFN foundation model | 12 (Colab) |
| Hybrid 1 | Logistic regression + TabPFN (validation-chosen weighted average) | 11 + 12 → 13 |
| Hybrid 2 | Random Forest + TabPFN (validation-chosen weighted average) | 11 + 12 → 13 |

## Folder layout (put the whole folder in Google Drive as `My Drive/diabetes_final`)

```
diabetes_final/
├── data/                       the two original CSVs (+ joint_dataset.csv, created by notebook 10)
├── joint_data.py               joint table, fixed split, weights, patient views, final rule
├── joint_models.py             preprocessing, weighted training, seed-averaged MLP, thresholds, metrics
├── tuning.py                   notebook 14: joint vs separate arms, fixed-epoch MLP, learning curves, bootstrap
├── screening.py                app prediction logic (one patient -> two results -> one answer)
├── app.py                      Streamlit app
├── requirements.txt            app requirements
├── notebooks/
│   ├── 10_Joint_Dataset.ipynb             ✅ run (outputs included)
│   ├── 11_Joint_MLP_LR_RF.ipynb           ✅ run (outputs included)
│   ├── 12_Joint_TabPFN.ipynb              ✅ run in Colab (CPU)
│   ├── 13_Hybrids_and_Final_Results.ipynb ✅ run in Colab
│   ├── 11b_Transfer_and_Source_Experiments.ipynb ✅ run (outputs included)
│   ├── 14_Tuning_Joint_vs_Separate.ipynb  ✅ run in Colab on a GPU (sections 1–6 load saved checkpoints)
│   ├── 15_Comparison_Summary.ipynb        ✅ reads notebook 14's results: comparison tables + figure (seconds)
│   └── 16_Final_Models_for_App.ipynb      ✅ final tuned models, choice of the app model, app settings (Colab, ~1 min)
├── results/                    predictions, tables and settings written by the notebooks
├── models/final/               app models (both approaches, built by notebook 16) + app_config.json
├── USER_GUIDE.md               user documentation for the app (target user, how to use it, reading the result)
├── results/tuning/             checkpoints of notebook 14 (delete one to recompute that step)
└── tests/                      74 unit tests (test_joint.py, test_tuning.py, test_screening.py):  python -m pytest tests -v
```

## Final results (test sets; joint training, tuned in notebook 14; thresholds chosen on selection rows only)

| Model | UCI ROC-AUC | UCI recall | UCI F1 | CDC ROC-AUC | CDC recall | CDC F1 |
|---|---|---|---|---|---|---|
| Model 1: Neural network (MLP, 5 networks, fixed epochs) | 0.907 | 0.914 | 0.877 | 0.816 | 0.599 | 0.474 |
| Model 2: TabPFN (GPU, 2,000-row CDC context) | 0.932 | 0.886 | 0.899 | 0.810 | 0.669 | 0.464 |
| Hybrid 1: LR + TabPFN (30% / 70%) | 0.930 | 0.943 | 0.917 | 0.812 | 0.607 | 0.469 |
| Hybrid 2: RF + TabPFN (65% / 35%) | 0.952 | 0.914 | 0.914 | 0.812 | 0.671 | 0.469 |

UCI test set: 51 patients (one patient changes recall by about 3 points); CDC test set: 45,895 respondents.
Joint vs separate training (notebooks 14–15): average ROC-AUC 0.871 vs 0.880, difference −0.009
(95% bootstrap CI −0.021 to +0.0002, not significant), so the team kept joint training as agreed in advance.

**Model used by the app:** chosen in notebook 16 as the best of the four on the **selection rows** (see
`models/final/app_config.json` → `app_model`). If it needs TabPFN and TabPFN cannot be loaded, the app uses
`fallback_model` (the best model without TabPFN) and says so on screen.

## Key design decisions (useful for the report and supervisor meetings)

1. **Joint training:** every model is trained once on UCI + CDC together, with balanced weights so the 251 UCI patients
   count as much as the 229,000 CDC respondents.
2. **Sex is not used by any model.** In the UCI hospital sample 88% of women but 58% of men were diabetic, and a first
   version flagged every symptom-free woman as at risk. Removing sex made results identical for women and men at a
   small UCI cost (Random Forest ROC-AUC 0.975 → 0.955). Notebook 13 includes a fairness check by sex.
3. **Out-of-fold UCI selection:** UCI's 40-patient validation set gave unreliable thresholds, so UCI uses 5-fold
   out-of-fold predictions on all 200 training patients.
4. **Seed-averaged MLP:** a single network's UCI score varied from 0.90 to 0.95 with the random seed; averaging
   5 networks makes the result stable.
5. **Real hybrids:** blend weights are limited to 0.10–0.90, so both parts always contribute.
6. **One patient, two results, one answer:** the app asks one questionnaire; the app model scores a symptom view and
   a lifestyle view, each compared with that dataset's threshold; Low / Moderate / High risk combines the two.
   The app also shows one **overall probability of diabetes**: the average of the two probabilities (equal weight,
   as in training). Neither the overall probability nor the risk level can be tested on held-out data, because no
   patient appears in both datasets; both are transparent combination rules.
   (An earlier version used a vote of all four models; the supervisor suggested one model for a clearer, faster app.
   Notebook 16 still reports the vote's test results for comparison.) The per-dataset results
   are tested on held-out data; the final rule cannot be (no patient appears in both datasets).

## Run order

1. **10 and 11 are already run** (outputs included). Don't re-run them unless needed: they take ~30 min, and re-running
   in Colab saves the models with Colab's scikit-learn version (then update `requirements.txt` to match).
2. **12_Joint_TabPFN** in Colab: GPU runtime if available; add the Colab secret `TABPFN_TOKEN`. GPU ≈ 10–20 min,
   CPU ≈ 40–60 min.
3. **13_Hybrids_and_Final_Results**: in Colab (CPU is fine), ~1 min. Writes `models/final_config.json` for the app.
4. **14_Tuning_Joint_vs_Separate** (optimisation and joint-vs-separate comparison): in Colab with a **T4 GPU**
   runtime and the `TABPFN_TOKEN` secret. Sections 1–6 load the saved checkpoints in `results/tuning/` (seconds);
   section 7 (TabPFN, 3 context sizes × 2 arms) takes about 20–40 min. Set `RESUME = False` to recompute everything
   (sections 1–6 then take about 40 min on CPU). Writes `results/tuning_decision.json` with the winner.
5. **16_Final_Models_for_App**: set `APPROACH` ("joint" or "separate") at the top, then Run all (Colab, CPU is
   fine, about 1 minute). The tuned models for both approaches are already in `models/final/`; this notebook chooses
   the **app model** (and the fallback) on the selection rows and writes `models/final/app_config.json`, which the
   app reads. To force a model, set `APP_MODEL` in section 4.
6. **App** (on your laptop):
   ```
   pip install -r requirements.txt
   export TABPFN_TOKEN=<your key>        # Windows PowerShell:  $env:TABPFN_TOKEN="<your key>"
   streamlit run app.py
   ```
   Without TabPFN or the token, the app uses the **fallback model** (no TabPFN needed) and says so on screen.

## Data split (same rows everywhere)

Duplicates removed from both datasets. UCI: 160 / 40 / 51 (train / validation / test), stratified.
CDC: 146,862 / 36,717 / 45,895, group-aware (identical answer profiles never cross splits). This reproduces the
teammate's split method; his saved files show 45,887 CDC test rows, a small difference caused by a different
scikit-learn version, which is why the split is now stored in a file.
The split is stored in `data/joint_dataset.csv`, so every notebook uses exactly the same rows.

**Selection rows** (used for tuning, thresholds and hybrid weights; never the test rows): CDC validation rows, and
5-fold out-of-fold predictions for the 200 UCI training/validation patients (40 validation patients alone were too few).

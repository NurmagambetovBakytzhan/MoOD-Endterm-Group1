"""Build explanation_en.md and explanation_ru.md: beginner-friendly explanations of the whole project.

Every number is filled in from results/ (metrics.json, derived.json, data_quality.json, tests.json),
so scripts/check_numbers.py can verify both files.

    python src/derived.py && python scripts/build_explanations.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from facts import MEMBERS, REFERENCES, RES, ROOT, f3, facts  # noqa: E402


def values():
    F = facts()
    M, sw, imp, w, P = F["M"], F["sw"], F["imp"], F["w"], F["parts"]
    D = json.loads((RES / "derived.json").read_text())
    mid = F["mid"]
    C, S = D["counts"], D["s_worked"]
    ex = D["example_row"]
    V = dict(A=MEMBERS["A"], T=MEMBERS["T"], N=MEMBERS["N"], repo=F["repo"])
    V.update(n_total=f"{D['n_total_used']:,}", n_vuln=D["n_vulnerable_total"],
             n_train=f"{P['train']['n']:,}", v_train=P["train"]["n_vulnerable"],
             n_valA=f"{P['valA']['n']:,}", v_valA=P["valA"]["n_vulnerable"],
             n_valB=f"{P['valB']['n']:,}", v_valB=P["valB"]["n_vulnerable"],
             n_test=f"{P['test']['n']:,}", v_test=P["test"]["n_vulnerable"],
             test_safe=f"{D['test_safe']:,}", ratio=f"{D['test_safe_per_vulnerable']:.0f}",
             removed=F["n_removed"])
    # midterm
    V.update(mid_found=D["midterm_codebert"]["found"], mid_missed=D["midterm_codebert"]["missed"],
             mid_fa=D["midterm_codebert"]["false_alarms"], mid_flagged=D["midterm_codebert"]["flagged"],
             mid_macro=f3(mid["codebert_finetune"]["macro_f1"]), mid_f1v=f3(mid["codebert_finetune"]["f1_vulnerable"]),
             mid_acc=f"{100 * mid['codebert_finetune']['accuracy']:.1f}%",
             mlp_macro=f3(mid["frozen_mlp"]["macro_f1"]),
             maj_acc=f"{100 * mid['majority_baseline']['accuracy']:.1f}%", maj_macro=f3(mid["majority_baseline"]["macro_f1"]))
    # endterm test results
    for cond, tag in (("clean", "c"), ("missing_10", "m10"), ("noise_10", "n10")):
        for pol, p in (("static_baseline", "st"), ("new_method_alone", "nn"), ("adaptive", "ad")):
            v, c = sw[cond][pol], C[cond][pol]
            V[f"{tag}_{p}_macro"] = f3(v["macro_f1"])
            V[f"{tag}_{p}_f1v"] = f3(v["f1_vulnerable"])
            V[f"{tag}_{p}_acc"] = f"{100 * v['accuracy']:.1f}%"
            V[f"{tag}_{p}_found"] = c["found"]
            V[f"{tag}_{p}_missed"] = c["missed"]
            V[f"{tag}_{p}_fa"] = c["false_alarms"]
    V.update(m20_st=f3(sw["missing_20"]["static_baseline"]["macro_f1"]), m20_ad=f3(sw["missing_20"]["adaptive"]["macro_f1"]),
             n20_st=f3(sw["noise_20"]["static_baseline"]["macro_f1"]), n20_ad=f3(sw["noise_20"]["adaptive"]["macro_f1"]),
             svm_clean=F["clean"]["fixed_svm"],
             pp_n10=f"{imp['noise_10']['abs_f1_improvement_pp']:+.2f}", pp_m10=f"{imp['missing_10']['abs_f1_improvement_pp']:+.2f}",
             pp_m20=f"{imp['missing_20']['abs_f1_improvement_pp']:+.2f}",
             rec_n10=f"{imp['noise_10']['recovery_pct']:.1f}%", rel_n10=f"{imp['noise_10']['rel_f1_improvement_pct']:.2f}%",
             fnred_n10=f"{imp['noise_10']['missed_defect_reduction_pct']:.2f}%",
             lat_n10=f"{imp['noise_10']['latency_reduction_pct']:.2f}%", lat_m10=f"{imp['missing_10']['latency_reduction_pct']:.2f}%")
    # models
    for k, v in F["models"].items():
        V[f"{k}_ms"] = f"{v['latency_ms_per_1000']:.1f}"
        V[f"{k}_fit"] = f"{v['fit_seconds']:.1f}"
        V[f"{k}_valA"] = f3(M["valA_table"]["clean"][k]["f1"])
    V.update(run_min=f"{F['run_s'] / 60:.1f}", wa=w["a"], wb=w["b"], wc=w["c"], n_grid=w["n_grid"],
             n_near=w["n_within_0.001_of_best"],
             e1=f"{M['band_edges']['noise'][0]:.2f}", e2=f"{M['band_edges']['noise'][1]:.2f}",
             e3=f"{M['band_edges']['noise'][2]:.2f}",
             rp_n_st=F["replay"]["noise"]["static_baseline"], rp_n_ad=F["replay"]["noise"]["adaptive"],
             rp_n_nn=F["replay"]["noise"]["new_method_alone"],
             rp_m_st=F["replay"]["missing"]["static_baseline"], rp_m_ad=F["replay"]["missing"]["adaptive"],
             ev_m=F["replay_events"]["missing"], ev_n=F["replay_events"]["noise"],
             n_tests=F["n_tests"], n_pass=F["tests_passed"])
    # worked S(m) example, band noise:mid
    for m in ("rf", "svm", "mlp", "nn"):
        for k, x in S["noise:mid"][m].items():
            V[f"s_{m}_{k}"] = f"{x:.3f}" if k in ("a_term", "b_term", "c_term", "S", "f1_norm", "r_norm", "e_norm") else (
                f"{x:.4f}" if k != "e_raw" else f"{x:.2f}")
    V["s_clean_rf"] = f"{S['clean']['rf']['S']:.3f}"
    V["s_clean_nn"] = f"{S['clean']['nn']['S']:.3f}"
    # example row
    V["ex_clean"] = ", ".join(f"{x:.3f}" for x in ex["clean"])
    V["ex_miss"] = ", ".join("—" if x is None else f"{x:.3f}" for x in ex["missing_10"])
    V["ex_noise"] = ", ".join(f"{x:.3f}" for x in ex["noise_10"])
    gaps = [i for i, x in enumerate(ex["missing_10"]) if x is None]
    V["ex_gap_mean"] = f"{ex['train_mean'][gaps[0]]:.3f}" if gaps else "—"
    ch = [i for i, (a, b) in enumerate(zip(ex["clean"], ex["noise_10"])) if a != b]
    V["ex_noise_from"] = f"{ex['clean'][ch[0]]:.3f}" if ch else "—"
    V["ex_noise_to"] = f"{ex['noise_10'][ch[0]]:.3f}" if ch else "—"
    V["refs"] = "\n".join(f"- {r}" for r in REFERENCES)
    V["sel"] = ", ".join(f"{k} → {v.upper()}" for k, v in w["selection_map"].items())
    return V


EN = """# The project explained simply — MoOD Endterm II, Group 1

Team: **{A}**, **{T}**, **{N}**. Code and all results: {repo}

This text is written for someone who has never seen the project. It explains **what the midterm was**,
**what the endterm adds**, **every step with real numbers**, and ends with a **glossary**.
Every number here comes from the files in `results/` (a script checks this automatically).

---

## Part 0. The whole project in five sentences

1. Some Java functions contain security bugs ("vulnerabilities"); finding them by hand is slow and expensive.
2. In the **midterm** we taught a computer to flag suspicious functions, using a model called CodeBERT.
3. In real life the data that reach such a system are sometimes **damaged**: values go missing, or get scrambled.
4. In the **endterm** we built a **controller**: for every new group of functions it checks how damaged the data are and
   automatically picks the model that works best for that level of damage.
5. Result: with scrambled ("noisy") data the usual model stops finding anything, while the controller keeps working;
   with missing data the usual model already copes, so the controller adds little. We report both honestly.

---

## Part 1. Context: what the midterm was about

### 1.1 The task

- Input: the source code of **one Java function** (a small piece of a program).
- Output: **"vulnerable" (1)** or **"not vulnerable" (0)**.
- This is called **binary classification** (two possible answers).

### 1.2 The data

- Public dataset "X₁ with P₃" from the research project *rmusab/vul-llm-finetune* (GitHub).
- We use **{n_total}** functions. Only **{n_vuln}** of them are vulnerable.
- In the test part there are **{v_test} vulnerable** and **{test_safe} safe** functions: about **1 vulnerable per {ratio} safe**.
  This is called **class imbalance**, and it makes the task hard.

### 1.3 Why "accuracy" is misleading here

A model that **always** answers "safe" never finds a single bug, yet it is "right" {maj_acc} of the time on the test set,
because almost everything is safe. So accuracy alone means almost nothing here. That is why we use **F1 / macro F1**
(see glossary) and always show this "always safe" model (the **majority baseline**) next to our models.
Its macro F1 is **{maj_macro}** — any useful model must be above this.

### 1.4 What the midterm did

- **CodeBERT** is a ready-made AI model that has "read" millions of lines of code. It turns a function into
  **768 numbers** (an **embedding**) that describe the code.
- Method 1 (main): CodeBERT **fine-tuned** (re-trained a little) for our task. On the test set it **found {mid_found} of {v_test}**
  vulnerable functions, missed {mid_missed}, and raised {mid_fa} false alarms. Macro F1 **{mid_macro}**.
- Method 2 (alternative): CodeBERT **frozen** (not re-trained), its 768 numbers are given to a small neural network
  (sklearn **MLPClassifier**). Macro F1 **{mlp_macro}**.
- We also built a small **data warehouse** (SQLite database) that stores functions, labels, splits and experiment results.

**Important for the endterm:** the midterm saved the 768 numbers of every function to disk. The endterm **reuses** them,
so nothing had to be re-computed with CodeBERT.

---

## Part 2. What the endterm asks (Group 1)

The assignment (`endtermMoOD.docx`, Group 1 "Multi-criteria adaptive model selection") asks, in short:

1. Take several models and **damage the input data** on purpose: **5%, 10%, 20%** of values **missing** or **noisy**.
   The correct answers (labels) are never changed.
2. Build a **controller** that, for every batch of data, **measures data quality without looking at the answers**
   and **switches** to the best model for that quality level.
3. Choose the model with the formula **S(m) = a·F1(m) + b·R(m) + c·E(m)** (explained in Part 4.4).
4. Test one **new method** not used before by our group.
5. Compare **(a) a fixed model, (b) the new model alone, (c) the controller** on **exactly the same** damaged data.
6. Log every automatic switch, the inference time and how much quality the controller **recovers**.

**Why this matters for "Management of Organizational Data":** in a company, data quality is never perfect. This project
shows how to **measure** data quality automatically, **act** on it, and keep an **audit log** of every decision.

---

## Part 3. What "damaged data" looks like — a real example

Each function is a list of 768 numbers. Here are the **first 6 numbers** of one real test function:

| Version | First 6 of the 768 numbers |
|---|---|
| Clean | {ex_clean} |
| 10% missing | {ex_miss} |
| 10% noise | {ex_noise} |

- **Missing ("—")**: the value is lost, as if a sensor or service failed. Before the model sees it, the hole is filled with
  the **average of that number in the training data** (here {ex_gap_mean}). This is called **mean imputation**.
- **Noise**: the value is still there but wrong — here {ex_noise_from} became {ex_noise_to}. We add random Gaussian noise
  (4.0 × the normal spread of that number).
- About 10% of all 768 numbers are damaged this way (here you see only 6 of them). Every damage uses a fixed random
  **seed**, so every model gets **exactly the same** damaged data — a fair comparison.

---

## Part 4. What we built, step by step

### 4.1 Splitting the data (like practice tests and a final exam)

| Part | Functions | Vulnerable | What it is used for | Analogy |
|---|---|---|---|---|
| train | {n_train} | {v_train} | models learn from it | the textbook |
| val-A | {n_valA} | {v_valA} | measure each model per damage level, choose thresholds | practice test 1 |
| val-B | {n_valB} | {v_valB} | choose the weights a, b, c of the formula | practice test 2 |
| test | {n_test} | {v_test} | final comparison, answers looked at **once** | the final exam |

The original split of the dataset is kept. The validation part was cut into two halves (val-A, val-B) because the
assignment asks for a **separate validation stream** for the adaptation rules.

**Leakage check (a new finding):** {removed} training functions had **exactly the same 768 numbers** as a validation or
test function (long functions are cut at 512 tokens, so their beginnings look identical). That is like a final-exam
question appearing in the textbook. We removed them **from train only**; validation and test stay untouched.

### 4.2 Four models ("the pool")

| Model | In simple words | Training time | Time per 1000 functions | Macro F1, clean val-A |
|---|---|---|---|---|
| Random Forest (RF) | 300 decision trees vote | {rf_fit} s | {rf_ms} ms | {rf_valA} |
| SVM | draws a boundary between the classes | {svm_fit} s | {svm_ms} ms | {svm_valA} |
| MLPClassifier | the small neural network from the midterm | {mlp_fit} s | {mlp_ms} ms | {mlp_valA} |
| **PyTorch NN (new)** | a new neural network, 768 → 256 → 64 → 1 | {nn_fit} s | {nn_ms} ms | {nn_valA} |

- **Why a new neural network?** The rules say the new method must not be one our group used before. MLPClassifier was
  used in the midterm, so we wrote a new network in PyTorch with dropout (against over-fitting) and a loss that gives
  more weight to the rare vulnerable class.
- All four models use the same 768 numbers. Before learning, each fills missing values with the training average and
  scales the numbers (**StandardScaler**), both learned **from train only**.
- The fine-tuned CodeBERT from the midterm reads **source code**, not the 768 numbers, so it cannot get "damaged numbers".
  It is shown only as a reference.
- The whole endterm experiment took **{run_min} minutes** on an ordinary CPU.

### 4.3 The controller — like a dispatcher

Think of a dispatcher who looks at the weather and decides which truck to send. Our controller does the same
for every **batch** (a group of about 500 functions). It follows the **MAPE-K** loop:

1. **Monitor** — measure, **without the answers**: (a) what share of values are missing; (b) a "noise signal":
   how much more the numbers jump around than in the training data.
2. **Analyze** — put the batch into a **band**: clean, low, mid or high damage. The borders were set on validation data:
   missing 2.5% / 7.5% / 15%; noise signal {e1} / {e2} / {e3}.
3. **Plan** — look up, for that band, which model has the highest score S(m) (Part 4.4) and that band's best threshold.
4. **Execute** — run that model on the batch. If the band or model changed, write an **event** into the log:
   *trigger* (what changed), *previous state*, *action*, *new state*, *outcome*.
5. **Knowledge** — keep the settings, the data version (file fingerprints, SHA-256) and the history of events.

The controller's choices: {sel}.
In words: **Random Forest** for clean data and any missing values; the **new neural network** for medium and high noise.

### 4.4 The formula S(m) with a worked example

**S(m) = a·F1(m) + b·R(m) + c·E(m)**, with a, b, c ≥ 0 and a + b + c = 1.

- **F1(m)** — how good model m is (macro F1 on val-A for that band).
- **R(m)** — **robustness**: what share of its clean-data quality the model keeps (F1 in band ÷ F1 on clean data).
- **E(m)** — **efficiency**: speed (we use log10 of functions per second, because speeds differ by a factor of hundreds).
- Each of the three is rescaled to 0…1 between the four models (worst = 0, best = 1), so they can be added.
- The weights were **not** picked by hand: we tried all {n_grid} combinations (step 0.1) on val-B and kept the best:
  **a = {wa}, b = {wb}, c = {wc}**.

**Worked example — band "noise: mid" (about 10% noisy values):**

| Model | F1 (raw) | R (raw) | F1 0…1 | R 0…1 | E 0…1 | a·F1 | b·R | c·E | **S** |
|---|---|---|---|---|---|---|---|---|---|
| RF | {s_rf_f1_raw} | {s_rf_r_raw} | {s_rf_f1_norm} | {s_rf_r_norm} | {s_rf_e_norm} | {s_rf_a_term} | {s_rf_b_term} | {s_rf_c_term} | **{s_rf_S}** |
| SVM | {s_svm_f1_raw} | {s_svm_r_raw} | {s_svm_f1_norm} | {s_svm_r_norm} | {s_svm_e_norm} | {s_svm_a_term} | {s_svm_b_term} | {s_svm_c_term} | **{s_svm_S}** |
| MLP | {s_mlp_f1_raw} | {s_mlp_r_raw} | {s_mlp_f1_norm} | {s_mlp_r_norm} | {s_mlp_e_norm} | {s_mlp_a_term} | {s_mlp_b_term} | {s_mlp_c_term} | **{s_mlp_S}** |
| NN (new) | {s_nn_f1_raw} | {s_nn_r_raw} | {s_nn_f1_norm} | {s_nn_r_norm} | {s_nn_e_norm} | {s_nn_a_term} | {s_nn_b_term} | {s_nn_c_term} | **{s_nn_S}** |

RF is slightly more accurate here, but the new NN keeps more of its quality under noise (R) and is faster (E),
so its total S is higher and the controller picks the **NN**. On clean data RF wins (S = {s_clean_rf} vs {s_clean_nn} for the NN).

---

## Part 5. Results (test set, looked at once)

### 5.1 The main comparison

"Found" = vulnerable functions correctly flagged (out of {v_test}). "False alarms" = safe functions flagged by mistake.

| Situation | Policy | Macro F1 | Found | Missed | False alarms |
|---|---|---|---|---|---|
| Clean data | fixed model (RF) | {c_st_macro} | {c_st_found} | {c_st_missed} | {c_st_fa} |
| Clean data | new NN alone | {c_nn_macro} | {c_nn_found} | {c_nn_missed} | {c_nn_fa} |
| Clean data | controller | {c_ad_macro} | {c_ad_found} | {c_ad_missed} | {c_ad_fa} |
| 10% noise | fixed model (RF) | **{n10_st_macro}** | **{n10_st_found}** | {n10_st_missed} | {n10_st_fa} |
| 10% noise | new NN alone | {n10_nn_macro} | {n10_nn_found} | {n10_nn_missed} | {n10_nn_fa} |
| 10% noise | controller | **{n10_ad_macro}** | **{n10_ad_found}** | {n10_ad_missed} | {n10_ad_fa} |
| 10% missing | fixed model (RF) | {m10_st_macro} | {m10_st_found} | {m10_st_missed} | {m10_st_fa} |
| 10% missing | new NN alone | {m10_nn_macro} | {m10_nn_found} | {m10_nn_missed} | {m10_nn_fa} |
| 10% missing | controller | {m10_ad_macro} | {m10_ad_found} | {m10_ad_missed} | {m10_ad_fa} |

### 5.2 What this means

- **With noise, the fixed model breaks completely.** At 10% noise it flags **nothing**: found {n10_st_found}, macro F1
  {n10_st_macro} — the same as the "always safe" model. Nobody would notice, because the system still "runs".
- **The controller notices and switches** to the new NN. It finds {n10_ad_found} vulnerable functions and reaches macro F1
  {n10_ad_macro}: **{pp_n10} percentage points**, and it **recovers {rec_n10}** of the lost quality.
  Missed vulnerable functions drop by {fnred_n10}. It is also faster here ({lat_n10} less time), because the NN is faster than RF.
- **With missing values there is almost nothing to fix.** Filling holes with the average works well for RF, so its quality
  hardly changes ({m10_st_macro} at 10% missing vs {c_st_macro} clean). The controller is {pp_m10} points vs the fixed model
  at 10% and {pp_m20} points at 20% missing ({m20_st} → {m20_ad}).
- **Trade-off between "found" and "false alarms".** A model that flags more functions finds more bugs but also raises more
  false alarms. Macro F1 balances both; the NN alone finds more but raises far more false alarms.
- **Compared with the midterm:** the fine-tuned CodeBERT found {mid_found} of {v_test} on clean data (macro F1 {mid_macro}).
  It stays the strongest model on clean data, but it cannot be used in this experiment (it reads code, not the 768 numbers).
  The endterm is about **staying reliable when data get worse**, not about beating the midterm on clean data.

**Hypothesis** (from the report): "with 10% damaged values, the controller beats the fixed model and recovers at least 50%
of its loss". **Noise: confirmed** (recovery {rec_n10}). **Missing values: not confirmed** — the fixed model did not lose
quality, so there was nothing to recover. Both outcomes are reported.

### 5.3 The acceptance test ("replay")

The assignment asks to replay **clean → 10% damaged → clean** batches. We used 9 test batches: 1–3 clean, 4–6 damaged,
7–9 clean, the same batches for every policy.

- The controller switched **automatically** at batch 4 (into the damaged band) and back at batch 7:
  {ev_m} events in the missing-value replay, {ev_n} in the noise replay.
- During the noisy batches: fixed model macro F1 {rp_n_st}, new NN alone {rp_n_nn}, controller {rp_n_ad}.
- During the missing-value batches: fixed model {rp_m_st}, controller {rp_m_ad}.
- Every event is in `results/adaptation_log.jsonl`, and `python demo.py --kind noise` shows it live.

### 5.4 Checks of the model ({n_pass} of {n_tests} passed)

1. **Functional validity** — every model accepts damaged input and returns valid scores; the controller logs events with all five fields.
2. **Inference performance** — the controller's own decision takes only a millisecond or two per batch.
3. **Data quality** — no overlap between train and validation/test; the damage rate is what we asked for; labels unchanged.
4. **Reproducibility** — the same seed gives the same damage and the same model; a second full run gave identical test results.
5. **Test discipline** — the test answers were read exactly once.

---

## Part 6. Where each requirement of the assignment is done

| Requirement (assignment text) | What we did | Where to see it |
|---|---|---|
| Three publications, research gap, one measurable hypothesis | Cruz 2018, Rabanser 2019, Gama 2014; hypothesis with a 50% recovery target | report §1 |
| Public dataset URL, version, licence, data dictionary, preprocessing changes | all listed | README "Dataset", report §2 |
| Independent train / validation / test; preprocessing fitted on train only; duplicate and target leakage checks | val split into val-A / val-B; imputer and scaler fitted on train; {removed} leaked rows removed from train | `results/data_quality.json`, report §2 |
| Compare corrected baseline, new method alone, adaptive policy on identical batches | fixed RF vs new NN vs controller, same seeds | report Tables 1–2 |
| Rules selected on validation, never on test labels | thresholds and bands on val-A, weights on val-B; test read once | check "test labels read once" |
| At least two metrics, one visualisation, limitations | accuracy, precision, recall, macro F1, recovery, time, number of switches; 5 figures | report §4, §6 |
| Reuse AdaptiveController; reproduce the static baseline | no controller existed in the midterm → written from scratch (stated openly); static baseline = best model on clean val-A | `src/controller.py` |
| New neural network with a training-fitted scaler | PyTorch NN | `src/models.py` |
| 5/10/20% missing or noisy values with fixed seeds, labels unchanged | both kinds | `src/degrade.py` |
| Multi-criteria score, normalised components, weights fixed on validation | S(m), min-max, grid on val-B | Part 4.4 above |
| Monitor missing-feature rate per batch, switch automatically when the band changes | Monitor / Analyze / Plan / Execute / Knowledge | `results/adaptation_log.jsonl` |
| Acceptance experiment: clean, 10% degraded, clean | replay with switches and recovery | report Figure 2, `demo.py` |
| Three model checks, one adaptation event with five fields | {n_tests} checks, {n_pass} pass | `results/tests.json` |
| Formulas: absolute / relative F1 improvement, missed-defect reduction, latency reduction, recovery | all computed | report Table 3 |
| Code, notebook with output, repository, environment, README; short report 2–4 pages | all present; report is 4 pages | repository |

---

## Part 7. Common misreadings of our numbers

- **"Macro F1 0.55–0.58 is low."** Macro F1 is the average of the F1 for "safe" (close to 1) and the F1 for "vulnerable"
  (low, because vulnerable functions are rare and hard). The floor is {maj_macro} (the "always safe" model).
  The research paper behind the dataset reports similar difficulty.
- **"Accuracy {n10_st_acc} for the fixed model at 10% noise is good."** No: at that point it flags nothing and misses all {v_test}
  vulnerable functions. High accuracy here only means "almost everything is safe".
- **"The controller is worse at 10% missing, so the project failed."** No: the goal is to measure when switching helps.
  It helps a lot with noise and is not needed with missing values — that is a useful finding for an organisation.
- **"The midterm model was better ({mid_macro}), so the endterm went backwards."** The midterm model works on clean code only.
  The endterm question is different: what happens when the input data are damaged.
- **"SVM was best on clean test ({svm_clean}), why not use it?"** Choosing a model by test results is cheating. We choose on
  validation, where RF was best. SVM is also about {svm_ms} ms per 1000 functions — far slower.
- **"Were the weights chosen by hand?"** No: by search on val-B. {n_near} of {n_grid} weight choices are almost equally good,
  so the exact weights are not unique, but the chosen models stay the same (checked by a second full run).

---

## Part 8. Who presents what

- **{A}** (slides 1–4): the problem, the research gap and hypothesis, the data and the leakage check.
- **{T}** (slides 5–7): the damage simulation, the four models, the controller and the formula S(m).
- **{N}** (slides 8–12): the results, the acceptance replay, the checks, the live demo, the limitations.

*Before the defense, check that the "who did what" answers match what each of you really did.*

---

## Part 9. Glossary

| Term | Simple meaning |
|---|---|
| Accuracy | share of all answers that are correct; misleading when one class is rare |
| Adaptation event | one automatic switch of the controller, written into the log |
| Band | a level of data damage: clean, low, mid, high |
| Baseline | a simple reference model to compare against |
| Batch | a group of functions processed together (about 500 here) |
| Binary classification | a task with two possible answers (vulnerable / not vulnerable) |
| Class imbalance | one answer is much rarer than the other (here about 1 : {ratio}) |
| CodeBERT | a pre-trained AI model that understands source code |
| Controller | our program that measures data quality and picks the model |
| Data leakage | when test information sneaks into training, making results look better than they are |
| Degradation | damaging data on purpose (missing or noisy values) to test robustness |
| Dropout | switching off random neurons during training so the network does not memorise |
| Early stopping | stopping training when validation quality stops improving |
| Efficiency (E) | how fast a model is; higher is better |
| Embedding | a list of numbers (here 768) that describes a piece of code |
| False alarm (FP, false positive) | a safe function flagged as vulnerable |
| Missed bug (FN, false negative) | a vulnerable function not flagged |
| F1 | a single score combining precision and recall; 1 is perfect |
| Macro F1 | the average of the F1 for each class; fair under imbalance |
| Fine-tuning | re-training a pre-trained model a little for a new task |
| Frozen model | a pre-trained model used as is, without re-training |
| Inference time / latency | time a model needs to give answers |
| Label | the correct answer for a function (vulnerable or not) |
| MAPE-K | Monitor, Analyze, Plan, Execute, Knowledge: a standard loop for self-adapting systems |
| Majority baseline | a model that always gives the most common answer ("safe") |
| Mean imputation | filling a missing value with the average from the training data |
| MLPClassifier | a small neural network from the scikit-learn library (used in the midterm) |
| Noise | random errors added to values |
| Normalisation (min-max) | rescaling values to the range 0…1 |
| Percentage point (pp) | difference between two percentages (0.50 → 0.55 is +5 pp) |
| Precision | of all functions flagged, the share that really are vulnerable |
| PyTorch | a library for building neural networks (used for the new method) |
| Random Forest | many decision trees that vote |
| Recall | of all vulnerable functions, the share that were found |
| Recovery | the share of lost quality that the controller wins back |
| Robustness (R) | how much quality a model keeps when data are damaged |
| Seed | a fixed starting number for randomness, so results can be repeated |
| SHA-256 | a fingerprint of a file; it changes if the file changes |
| StandardScaler | rescales each number to mean 0 and spread 1 |
| SVM | a model that draws the widest possible boundary between the classes |
| Threshold | the score above which a function is called "vulnerable" |
| Train / validation / test | data for learning / for choosing settings / for the final, one-time check |
| Throughput | how many functions per second a model processes |
| Vulnerability | a security bug in code |
| Data warehouse | the database where the project stores data and results (midterm) |

---

## References

{refs}
"""


RU = """# Проект простыми словами — MoOD Endterm II, Группа 1

Команда: **{A}**, **{T}**, **{N}**. Код и все результаты: {repo}

Этот текст для человека, который проект никогда не видел. Здесь объясняется, **что было в мидтерме**,
**что добавляет эндтерм**, **каждый шаг на реальных числах**, а в конце есть **глоссарий**.
Все числа взяты из файлов в `results/` (скрипт проверяет это автоматически).

---

## Часть 0. Весь проект в пяти предложениях

1. В некоторых Java-функциях есть ошибки безопасности («уязвимости»); искать их вручную долго и дорого.
2. В **мидтерме** мы научили компьютер отмечать подозрительные функции с помощью модели CodeBERT.
3. В реальной жизни данные, которые приходят в такую систему, иногда **испорчены**: значения пропадают или искажаются.
4. В **эндтерме** мы сделали **контроллер**: для каждой новой группы функций он проверяет, насколько испорчены данные,
   и сам выбирает модель, которая лучше всего работает при таком уровне порчи.
5. Итог: при зашумлённых данных обычная модель перестаёт находить что-либо, а контроллер продолжает работать;
   при пропусках обычная модель и так справляется, и контроллер почти ничего не добавляет. Мы честно показываем оба результата.

---

## Часть 1. Контекст: о чём был мидтерм

### 1.1 Задача

- Вход: исходный код **одной Java-функции** (маленький кусок программы).
- Выход: **«уязвима» (1)** или **«не уязвима» (0)**.
- Это называется **бинарная классификация** (два возможных ответа).

### 1.2 Данные

- Открытый набор данных «X₁ with P₃» из исследовательского проекта *rmusab/vul-llm-finetune* (GitHub).
- Мы используем **{n_total}** функций. Уязвимых из них всего **{n_vuln}**.
- В тестовой части **{v_test} уязвимых** и **{test_safe} безопасных** функций: примерно **1 уязвимая на {ratio} безопасных**.
  Это называется **дисбаланс классов**, и из-за него задача трудная.

### 1.3 Почему «accuracy» (доля верных ответов) здесь обманывает

Модель, которая **всегда** отвечает «безопасно», не находит ни одной ошибки, но «права» в {maj_acc} случаев на тесте,
потому что почти всё безопасно. Поэтому одна accuracy здесь почти ничего не значит. Мы используем **F1 / macro F1**
(см. глоссарий) и всегда показываем рядом эту модель «всегда безопасно» (**majority baseline**).
Её macro F1 = **{maj_macro}** — любая полезная модель должна быть выше.

### 1.4 Что сделали в мидтерме

- **CodeBERT** — готовая ИИ-модель, которая «прочитала» миллионы строк кода. Она превращает функцию в
  **768 чисел** (**эмбеддинг**), которые описывают код.
- Метод 1 (основной): CodeBERT **дообучили** (fine-tuning) под нашу задачу. На тесте он **нашёл {mid_found} из {v_test}**
  уязвимых функций, пропустил {mid_missed} и дал {mid_fa} ложных тревог. Macro F1 **{mid_macro}**.
- Метод 2 (альтернативный): CodeBERT **заморожен** (не дообучается), его 768 чисел подаются в маленькую нейросеть
  (sklearn **MLPClassifier**). Macro F1 **{mlp_macro}**.
- Ещё мы построили небольшое **хранилище данных** (база SQLite): функции, метки, разбиение и результаты экспериментов.

**Важно для эндтерма:** мидтерм сохранил 768 чисел каждой функции на диск. Эндтерм их **переиспользует**,
поэтому CodeBERT заново запускать не пришлось.

---

## Часть 2. Что требует эндтерм (Группа 1)

Задание (`endtermMoOD.docx`, Группа 1 «Multi-criteria adaptive model selection») коротко требует:

1. Взять несколько моделей и **специально испортить входные данные**: **5%, 10%, 20%** значений **пропущены** или
   **зашумлены**. Правильные ответы (метки) никогда не меняются.
2. Построить **контроллер**, который для каждого пакета данных **измеряет качество данных, не глядя на ответы**,
   и **переключается** на лучшую модель для этого уровня качества.
3. Выбирать модель по формуле **S(m) = a·F1(m) + b·R(m) + c·E(m)** (объяснено в части 4.4).
4. Проверить один **новый метод**, которого раньше у нашей группы не было.
5. Сравнить **(а) фиксированную модель, (б) новую модель отдельно, (в) контроллер** на **одинаково** испорченных данных.
6. Записывать каждое автоматическое переключение, время работы и сколько качества контроллер **возвращает**.

**Почему это важно для «Management of Organizational Data»:** в компании качество данных никогда не идеально. Проект
показывает, как **измерять** качество данных автоматически, **реагировать** на него и вести **журнал аудита** всех решений.

---

## Часть 3. Как выглядят испорченные данные — реальный пример

Каждая функция — это список из 768 чисел. Вот **первые 6 чисел** одной настоящей тестовой функции:

| Вариант | Первые 6 из 768 чисел |
|---|---|
| Чистые | {ex_clean} |
| 10% пропусков | {ex_miss} |
| 10% шума | {ex_noise} |

- **Пропуск («—»)**: значение потеряно, как будто сломался датчик или сервис. Перед моделью дыра заполняется
  **средним значением этого числа в обучающих данных** (здесь {ex_gap_mean}). Это называется **заполнение средним**.
- **Шум**: значение есть, но неправильное — здесь {ex_noise_from} стало {ex_noise_to}. Мы добавляем случайный гауссов шум
  (4.0 × обычный разброс этого числа).
- Так портится примерно 10% всех 768 чисел (здесь видно только 6). Каждая порча использует фиксированный **seed**,
  поэтому все модели получают **одни и те же** испорченные данные — сравнение честное.

---

## Часть 4. Что мы сделали, шаг за шагом

### 4.1 Разбиение данных (как пробные тесты и финальный экзамен)

| Часть | Функций | Уязвимых | Для чего | Аналогия |
|---|---|---|---|---|
| train | {n_train} | {v_train} | модели учатся на ней | учебник |
| val-A | {n_valA} | {v_valA} | оценка каждой модели при каждом уровне порчи, выбор порогов | пробный тест 1 |
| val-B | {n_valB} | {v_valB} | выбор весов a, b, c формулы | пробный тест 2 |
| test | {n_test} | {v_test} | финальное сравнение, ответы смотрим **один раз** | экзамен |

Исходное разбиение набора данных сохранено. Валидацию разрезали на две половины (val-A, val-B), потому что задание
требует **отдельный валидационный поток** для правил адаптации.

**Проверка утечки (новая находка):** у {removed} обучающих функций были **точно такие же 768 чисел**, как у функции из
валидации или теста (длинные функции обрезаются до 512 токенов, и их начала совпадают). Это как если бы вопрос с
экзамена был в учебнике. Мы удалили их **только из train**; валидацию и тест не трогали.

### 4.2 Четыре модели («пул»)

| Модель | Простыми словами | Обучение | Время на 1000 функций | Macro F1, чистая val-A |
|---|---|---|---|---|
| Random Forest (RF) | голосуют 300 деревьев решений | {rf_fit} с | {rf_ms} мс | {rf_valA} |
| SVM | проводит границу между классами | {svm_fit} с | {svm_ms} мс | {svm_valA} |
| MLPClassifier | маленькая нейросеть из мидтерма | {mlp_fit} с | {mlp_ms} мс | {mlp_valA} |
| **PyTorch NN (новая)** | новая нейросеть, 768 → 256 → 64 → 1 | {nn_fit} с | {nn_ms} мс | {nn_valA} |

- **Почему новая нейросеть?** По правилам новый метод не должен совпадать с тем, что группа уже использовала.
  MLPClassifier был в мидтерме, поэтому мы написали новую сеть на PyTorch с dropout (против переобучения) и функцией
  потерь, которая даёт больший вес редкому классу «уязвима».
- Все четыре модели используют одни и те же 768 чисел. Перед обучением каждая заполняет пропуски средним из train и
  масштабирует числа (**StandardScaler**) — и то, и другое обучено **только на train**.
- Дообученный CodeBERT из мидтерма читает **исходный код**, а не 768 чисел, поэтому ему нельзя подать «испорченные числа».
  Он показан только как ориентир.
- Весь эксперимент эндтерма занял **{run_min} минуты** на обычном процессоре.

### 4.3 Контроллер — как диспетчер

Представьте диспетчера, который смотрит на погоду и решает, какую машину отправить. Наш контроллер делает то же самое
для каждого **пакета** (группа примерно из 500 функций). Он работает по циклу **MAPE-K**:

1. **Monitor (наблюдение)** — измерить, **не глядя на ответы**: (а) долю пропущенных значений; (б) «шум-сигнал»:
   насколько сильнее числа «прыгают», чем в обучающих данных.
2. **Analyze (анализ)** — отнести пакет к **полосе**: чистые, слабая, средняя или сильная порча. Границы выбраны на
   валидации: пропуски 2.5% / 7.5% / 15%; шум-сигнал {e1} / {e2} / {e3}.
3. **Plan (план)** — посмотреть, у какой модели для этой полосы самый высокий S(m) (часть 4.4), и взять лучший порог полосы.
4. **Execute (выполнение)** — запустить эту модель на пакете. Если полоса или модель изменились, записать **событие**
   в журнал: *trigger* (что изменилось), *previous state*, *action*, *new state*, *outcome*.
5. **Knowledge (знания)** — хранить настройки, версию данных (отпечатки файлов SHA-256) и историю событий.

Выбор контроллера: {sel}.
Словами: **Random Forest** для чистых данных и любых пропусков; **новая нейросеть** при среднем и сильном шуме.

### 4.4 Формула S(m) на реальном примере

**S(m) = a·F1(m) + b·R(m) + c·E(m)**, где a, b, c ≥ 0 и a + b + c = 1.

- **F1(m)** — насколько хороша модель m (macro F1 на val-A для этой полосы).
- **R(m)** — **устойчивость**: какую долю своего качества на чистых данных модель сохраняет (F1 в полосе ÷ F1 на чистых).
- **E(m)** — **эффективность**: скорость (берём log10 числа функций в секунду, потому что скорости отличаются в сотни раз).
- Каждая из трёх величин пересчитывается в диапазон 0…1 между четырьмя моделями (худшая = 0, лучшая = 1), чтобы их можно было складывать.
- Веса **не** выбраны вручную: мы перебрали все {n_grid} вариантов (шаг 0.1) на val-B и оставили лучший:
  **a = {wa}, b = {wb}, c = {wc}**.

**Пример — полоса «шум: средний» (около 10% зашумлённых значений):**

| Модель | F1 | R | F1 0…1 | R 0…1 | E 0…1 | a·F1 | b·R | c·E | **S** |
|---|---|---|---|---|---|---|---|---|---|
| RF | {s_rf_f1_raw} | {s_rf_r_raw} | {s_rf_f1_norm} | {s_rf_r_norm} | {s_rf_e_norm} | {s_rf_a_term} | {s_rf_b_term} | {s_rf_c_term} | **{s_rf_S}** |
| SVM | {s_svm_f1_raw} | {s_svm_r_raw} | {s_svm_f1_norm} | {s_svm_r_norm} | {s_svm_e_norm} | {s_svm_a_term} | {s_svm_b_term} | {s_svm_c_term} | **{s_svm_S}** |
| MLP | {s_mlp_f1_raw} | {s_mlp_r_raw} | {s_mlp_f1_norm} | {s_mlp_r_norm} | {s_mlp_e_norm} | {s_mlp_a_term} | {s_mlp_b_term} | {s_mlp_c_term} | **{s_mlp_S}** |
| NN (новая) | {s_nn_f1_raw} | {s_nn_r_raw} | {s_nn_f1_norm} | {s_nn_r_norm} | {s_nn_e_norm} | {s_nn_a_term} | {s_nn_b_term} | {s_nn_c_term} | **{s_nn_S}** |

RF здесь чуть точнее, но новая NN лучше сохраняет качество при шуме (R) и быстрее (E), поэтому её итоговый S выше,
и контроллер выбирает **NN**. На чистых данных выигрывает RF (S = {s_clean_rf} против {s_clean_nn} у NN).

---

## Часть 5. Результаты (тест, смотрим один раз)

### 5.1 Главное сравнение

«Нашла» = верно отмеченные уязвимые функции (из {v_test}). «Ложные тревоги» = безопасные функции, отмеченные по ошибке.

| Ситуация | Политика | Macro F1 | Нашла | Пропустила | Ложные тревоги |
|---|---|---|---|---|---|
| Чистые данные | фиксированная модель (RF) | {c_st_macro} | {c_st_found} | {c_st_missed} | {c_st_fa} |
| Чистые данные | новая NN отдельно | {c_nn_macro} | {c_nn_found} | {c_nn_missed} | {c_nn_fa} |
| Чистые данные | контроллер | {c_ad_macro} | {c_ad_found} | {c_ad_missed} | {c_ad_fa} |
| Шум 10% | фиксированная модель (RF) | **{n10_st_macro}** | **{n10_st_found}** | {n10_st_missed} | {n10_st_fa} |
| Шум 10% | новая NN отдельно | {n10_nn_macro} | {n10_nn_found} | {n10_nn_missed} | {n10_nn_fa} |
| Шум 10% | контроллер | **{n10_ad_macro}** | **{n10_ad_found}** | {n10_ad_missed} | {n10_ad_fa} |
| Пропуски 10% | фиксированная модель (RF) | {m10_st_macro} | {m10_st_found} | {m10_st_missed} | {m10_st_fa} |
| Пропуски 10% | новая NN отдельно | {m10_nn_macro} | {m10_nn_found} | {m10_nn_missed} | {m10_nn_fa} |
| Пропуски 10% | контроллер | {m10_ad_macro} | {m10_ad_found} | {m10_ad_missed} | {m10_ad_fa} |

### 5.2 Что это значит

- **При шуме фиксированная модель полностью ломается.** При 10% шума она **ничего** не отмечает: нашла {n10_st_found},
  macro F1 {n10_st_macro} — как модель «всегда безопасно». Никто бы не заметил, ведь система продолжает «работать».
- **Контроллер замечает это и переключается** на новую NN. Найдено уязвимых функций: {n10_ad_found}, macro F1
  {n10_ad_macro}: **{pp_n10} процентного пункта**, и контроллер **возвращает {rec_n10}** потерянного качества.
  Пропущенных уязвимостей на {fnred_n10} меньше. Здесь он ещё и быстрее (время меньше на {lat_n10}), потому что NN быстрее RF.
- **При пропусках исправлять почти нечего.** Заполнение средним хорошо работает для RF, его качество почти не меняется
  ({m10_st_macro} при 10% пропусков против {c_st_macro} на чистых). Контроллер даёт {pp_m10} п.п. к фиксированной модели
  при 10% и {pp_m20} п.п. при 20% пропусков ({m20_st} → {m20_ad}).
- **Компромисс «нашла» против «ложных тревог».** Модель, которая отмечает больше функций, находит больше ошибок, но и
  чаще ошибается. Macro F1 учитывает обе стороны; NN отдельно находит больше, но даёт гораздо больше ложных тревог.
- **Сравнение с мидтермом:** дообученный CodeBERT на чистых данных нашёл {mid_found} из {v_test} (macro F1 {mid_macro}).
  На чистых данных он остаётся самым сильным, но в этом эксперименте его использовать нельзя (он читает код, а не 768 чисел).
  Эндтерм — про то, чтобы **оставаться надёжным, когда данные портятся**, а не про победу над мидтермом на чистых данных.

**Гипотеза** (из отчёта): «при 10% испорченных значений контроллер лучше фиксированной модели и возвращает не меньше
50% её потерь». **Шум: подтверждена** (recovery {rec_n10}). **Пропуски: не подтверждена** — фиксированная модель не
потеряла качество, возвращать было нечего. Оба исхода показаны.

### 5.3 Приёмочный тест («replay»)

Задание требует прогнать пакеты **чистые → 10% испорченные → чистые**. Мы взяли 9 тестовых пакетов: 1–3 чистые,
4–6 испорченные, 7–9 чистые, одинаковые для всех политик.

- Контроллер **сам** переключился на пакете 4 (в полосу порчи) и обратно на пакете 7:
  событий адаптации в прогоне с пропусками — {ev_m}, в прогоне с шумом — {ev_n}.
- На зашумлённых пакетах: фиксированная модель macro F1 {rp_n_st}, новая NN отдельно {rp_n_nn}, контроллер {rp_n_ad}.
- На пакетах с пропусками: фиксированная модель {rp_m_st}, контроллер {rp_m_ad}.
- Все события лежат в `results/adaptation_log.jsonl`, а `python demo.py --kind noise` показывает это вживую.

### 5.4 Проверки модели (прошло {n_pass} из {n_tests})

1. **Функциональная корректность** — каждая модель принимает испорченные данные и выдаёт корректные оценки;
   контроллер пишет события со всеми пятью полями.
2. **Скорость** — собственное решение контроллера занимает всего одну-две миллисекунды на пакет.
3. **Качество данных** — нет пересечений train с валидацией/тестом; доля порчи такая, как задано; метки не меняются.
4. **Воспроизводимость** — тот же seed даёт ту же порчу и ту же модель; второй полный запуск дал те же результаты на тесте.
5. **Дисциплина теста** — тестовые ответы прочитаны ровно один раз.

---

## Часть 6. Где выполнен каждый пункт задания

| Пункт задания | Что сделано | Где посмотреть |
|---|---|---|
| Три публикации, исследовательский разрыв, одна измеримая гипотеза | Cruz 2018, Rabanser 2019, Gama 2014; гипотеза с целью recovery 50% | отчёт §1 |
| Ссылка на открытый датасет, версия, лицензия, словарь данных, изменения препроцессинга | всё перечислено | README «Dataset», отчёт §2 |
| Независимые train / validation / test; препроцессинг только на train; проверка дубликатов и утечки | val разделён на val-A / val-B; импутер и скейлер на train; {removed} строк утечки удалены из train | `results/data_quality.json`, отчёт §2 |
| Сравнить исправленный baseline, новый метод и адаптивную политику на одинаковых пакетах | фиксированный RF, новая NN, контроллер, одни и те же seed | отчёт, таблицы 1–2 |
| Правила выбирать на валидации, никогда на метках теста | пороги и полосы на val-A, веса на val-B; тест прочитан один раз | проверка «test labels read once» |
| Минимум две метрики, одна визуализация, ограничения | accuracy, precision, recall, macro F1, recovery, время, число переключений; 5 рисунков | отчёт §4, §6 |
| Переиспользовать AdaptiveController; воспроизвести статический baseline | контроллера в мидтерме не было → написан с нуля (сказано открыто); baseline = лучшая модель на чистой val-A | `src/controller.py` |
| Новая нейросеть со скейлером, обученным на train | PyTorch NN | `src/models.py` |
| 5/10/20% пропусков или шума с фиксированными seed, метки не меняются | оба вида | `src/degrade.py` |
| Многокритериальная оценка, нормализованные компоненты, веса на валидации | S(m), min-max, перебор на val-B | часть 4.4 выше |
| Следить за долей пропусков в пакете, переключаться при смене полосы | Monitor / Analyze / Plan / Execute / Knowledge | `results/adaptation_log.jsonl` |
| Приёмочный эксперимент: чистые, 10% порчи, чистые | replay с переключениями и recovery | отчёт, рисунок 2, `demo.py` |
| Три проверки модели, одно событие адаптации с пятью полями | {n_tests} проверок, прошли {n_pass} | `results/tests.json` |
| Формулы: абсолютный и относительный прирост F1, снижение пропусков, снижение задержки, recovery | всё посчитано | отчёт, таблица 3 |
| Код, ноутбук с выводом, репозиторий, окружение, README; короткий отчёт 2–4 страницы | всё есть; отчёт 4 страницы | репозиторий |

---

## Часть 7. Частые неверные прочтения наших чисел

- **«Macro F1 0.55–0.58 — это мало».** Macro F1 — среднее из F1 для «безопасно» (почти 1) и F1 для «уязвимо» (низкий,
  потому что уязвимостей мало и их трудно найти). Нижняя граница — {maj_macro} (модель «всегда безопасно»).
  В научной статье, из которой взят датасет, задача тоже оказалась трудной.
- **«Accuracy {n10_st_acc} у фиксированной модели при 10% шума — хороший результат».** Нет: в этот момент она ничего не
  отмечает и пропускает все {v_test} уязвимых функций. Высокая accuracy здесь означает лишь «почти всё безопасно».
- **«При 10% пропусков контроллер хуже — значит, проект провалился».** Нет: цель — измерить, когда переключение помогает.
  При шуме оно сильно помогает, при пропусках не нужно — и это полезный вывод для организации.
- **«Модель мидтерма была лучше ({mid_macro}), значит, эндтерм — шаг назад».** Модель мидтерма работает только на чистом коде.
  Вопрос эндтерма другой: что происходит, когда входные данные испорчены.
- **«SVM был лучшим на чистом тесте ({svm_clean}), почему не он?»** Выбирать модель по тесту — это обман. Мы выбираем по
  валидации, где лучшим был RF. К тому же SVM работает около {svm_ms} мс на 1000 функций — намного медленнее.
- **«Веса выбрали вручную?»** Нет: перебором на val-B. {n_near} из {n_grid} вариантов весов почти одинаково хороши, поэтому
  точные веса не единственны, но выбранные модели остаются теми же (проверено вторым полным запуском).

---

## Часть 8. Кто что рассказывает

- **{A}** (слайды 1–4): проблема, исследовательский разрыв и гипотеза, данные и проверка утечки.
- **{T}** (слайды 5–7): симуляция порчи, четыре модели, контроллер и формула S(m).
- **{N}** (слайды 8–12): результаты, приёмочный прогон, проверки, живое демо, ограничения.

*Перед защитой проверьте, что ответы «кто что сделал» соответствуют тому, что каждый из вас реально делал.*

---

## Часть 9. Глоссарий

| Термин | Простое значение |
|---|---|
| Accuracy (доля верных ответов) | доля всех ответов, которые верны; обманывает, когда один класс редкий |
| Adaptation event (событие адаптации) | одно автоматическое переключение контроллера, записанное в журнал |
| Band (полоса) | уровень порчи данных: чистые, слабая, средняя, сильная |
| Baseline (базовая модель) | простая модель для сравнения |
| Batch (пакет) | группа функций, обрабатываемых вместе (здесь около 500) |
| Бинарная классификация | задача с двумя возможными ответами (уязвима / не уязвима) |
| Дисбаланс классов | один ответ встречается намного реже другого (здесь примерно 1 : {ratio}) |
| CodeBERT | заранее обученная ИИ-модель, которая понимает исходный код |
| Контроллер | наша программа, которая измеряет качество данных и выбирает модель |
| Data leakage (утечка данных) | когда информация из теста попадает в обучение, и результаты выглядят лучше, чем есть |
| Degradation (деградация, порча) | специальная порча данных (пропуски или шум) для проверки устойчивости |
| Dropout | случайное отключение нейронов при обучении, чтобы сеть не заучивала |
| Early stopping (ранняя остановка) | остановка обучения, когда качество на валидации перестаёт расти |
| Efficiency (эффективность, E) | насколько быстро работает модель; больше — лучше |
| Embedding (эмбеддинг) | список чисел (здесь 768), который описывает кусок кода |
| False positive (ложная тревога, FP) | безопасная функция, отмеченная как уязвимая |
| False negative (пропуск, FN) | уязвимая функция, которую не отметили |
| F1 | одна оценка, объединяющая precision и recall; 1 — идеально |
| Macro F1 | среднее F1 по каждому классу; честно при дисбалансе |
| Fine-tuning (дообучение) | небольшое переобучение готовой модели под новую задачу |
| Frozen (замороженная модель) | готовая модель, используемая как есть, без переобучения |
| Inference time / latency (время ответа) | сколько времени модель тратит на ответы |
| Label (метка) | правильный ответ для функции (уязвима или нет) |
| MAPE-K | Monitor, Analyze, Plan, Execute, Knowledge — стандартный цикл самоадаптивных систем |
| Majority baseline | модель, которая всегда даёт самый частый ответ («безопасно») |
| Mean imputation (заполнение средним) | заполнение пропуска средним значением из обучающих данных |
| MLPClassifier | маленькая нейросеть из библиотеки scikit-learn (была в мидтерме) |
| Noise (шум) | случайные ошибки, добавленные к значениям |
| Нормализация (min-max) | пересчёт значений в диапазон 0…1 |
| Процентный пункт (п.п.) | разница между двумя процентами (0.50 → 0.55 — это +5 п.п.) |
| Precision (точность) | из всех отмеченных функций — доля реально уязвимых |
| PyTorch | библиотека для нейросетей (на ней сделан новый метод) |
| Random Forest | много деревьев решений, которые голосуют |
| Recall (полнота) | из всех уязвимых функций — доля найденных |
| Recovery (восстановление) | доля потерянного качества, которую контроллер вернул |
| Robustness (устойчивость, R) | сколько качества модель сохраняет при порче данных |
| Seed | фиксированное начальное число для случайности, чтобы результат можно было повторить |
| SHA-256 | «отпечаток» файла; меняется, если файл изменился |
| StandardScaler | приводит каждое число к среднему 0 и разбросу 1 |
| SVM | модель, которая проводит максимально широкую границу между классами |
| Threshold (порог) | значение оценки, выше которого функция считается «уязвимой» |
| Train / validation / test | данные для обучения / для выбора настроек / для финальной разовой проверки |
| Throughput (пропускная способность) | сколько функций в секунду обрабатывает модель |
| Уязвимость | ошибка безопасности в коде |
| Хранилище данных (data warehouse) | база данных, где проект хранит данные и результаты (мидтерм) |

---

## Литература

{refs}
"""


def main():
    V = values()
    (ROOT / "explanation_en.md").write_text(EN.format(**V))
    (ROOT / "explanation_ru.md").write_text(RU.format(**V))
    print("wrote explanation_en.md, explanation_ru.md")


if __name__ == "__main__":
    main()

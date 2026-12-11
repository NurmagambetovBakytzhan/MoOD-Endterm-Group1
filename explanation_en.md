# The project explained simply — MoOD Endterm II, Group 1

Team: **Akhmetov**, **Nurbulatuly Tamirlan**, **Nurmagambetov**. Code and all results: https://github.com/NurmagambetovBakytzhan/MoOD-Endterm-Group1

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
- We use **22,868** functions. Only **636** of them are vulnerable.
- In the test part there are **119 vulnerable** and **4,457 safe** functions: about **1 vulnerable per 38 safe**.
  This is called **class imbalance**, and it makes the task hard.

### 1.3 Why "accuracy" is misleading here

A model that **always** answers "safe" never finds a single bug, yet it is "right" 97.4% of the time on the test set,
because almost everything is safe. So accuracy alone means almost nothing here. That is why we use **F1 / macro F1**
(see glossary) and always show this "always safe" model (the **majority baseline**) next to our models.
Its macro F1 is **0.493** — any useful model must be above this.

### 1.4 What the midterm did

- **CodeBERT** is a ready-made AI model that has "read" millions of lines of code. It turns a function into
  **768 numbers** (an **embedding**) that describe the code.
- Method 1 (main): CodeBERT **fine-tuned** (re-trained a little) for our task. On the test set it **found 64 of 119**
  vulnerable functions, missed 55, and raised 335 false alarms. Macro F1 **0.601**.
- Method 2 (alternative): CodeBERT **frozen** (not re-trained), its 768 numbers are given to a small neural network
  (sklearn **MLPClassifier**). Macro F1 **0.505**.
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
| Clean | -0.507, 0.170, 0.393, -0.009, -0.300, -0.362 |
| 10% missing | -0.507, —, 0.393, -0.009, -0.300, -0.362 |
| 10% noise | -0.507, 0.170, 0.497, -0.009, -0.300, -0.362 |

- **Missing ("—")**: the value is lost, as if a sensor or service failed. Before the model sees it, the hole is filled with
  the **average of that number in the training data** (here 0.138). This is called **mean imputation**.
- **Noise**: the value is still there but wrong — here 0.393 became 0.497. We add random Gaussian noise
  (4.0 × the normal spread of that number).
- About 10% of all 768 numbers are damaged this way (here you see only 6 of them). Every damage uses a fixed random
  **seed**, so every model gets **exactly the same** damaged data — a fair comparison.

---

## Part 4. What we built, step by step

### 4.1 Splitting the data (like practice tests and a final exam)

| Part | Functions | Vulnerable | What it is used for | Analogy |
|---|---|---|---|---|
| train | 13,161 | 387 | models learn from it | the textbook |
| val-A | 2,565 | 65 | measure each model per damage level, choose thresholds | practice test 1 |
| val-B | 2,566 | 65 | choose the weights a, b, c of the formula | practice test 2 |
| test | 4,576 | 119 | final comparison, answers looked at **once** | the final exam |

The original split of the dataset is kept. The validation part was cut into two halves (val-A, val-B) because the
assignment asks for a **separate validation stream** for the adaptation rules.

**Leakage check (a new finding):** 51 training functions had **exactly the same 768 numbers** as a validation or
test function (long functions are cut at 512 tokens, so their beginnings look identical). That is like a final-exam
question appearing in the textbook. We removed them **from train only**; validation and test stay untouched.

### 4.2 Four models ("the pool")

| Model | In simple words | Training time | Time per 1000 functions | Macro F1, clean val-A |
|---|---|---|---|---|
| Random Forest (RF) | 300 decision trees vote | 6.6 s | 49.4 ms | 0.617 |
| SVM | draws a boundary between the classes | 25.4 s | 2405.5 ms | 0.596 |
| MLPClassifier | the small neural network from the midterm | 7.3 s | 8.8 ms | 0.552 |
| **PyTorch NN (new)** | a new neural network, 768 → 256 → 64 → 1 | 2.5 s | 8.4 ms | 0.581 |

- **Why a new neural network?** The rules say the new method must not be one our group used before. MLPClassifier was
  used in the midterm, so we wrote a new network in PyTorch with dropout (against over-fitting) and a loss that gives
  more weight to the rare vulnerable class.
- All four models use the same 768 numbers. Before learning, each fills missing values with the training average and
  scales the numbers (**StandardScaler**), both learned **from train only**.
- The fine-tuned CodeBERT from the midterm reads **source code**, not the 768 numbers, so it cannot get "damaged numbers".
  It is shown only as a reference.
- The whole endterm experiment took **4.0 minutes** on an ordinary CPU.

### 4.3 The controller — like a dispatcher

Think of a dispatcher who looks at the weather and decides which truck to send. Our controller does the same
for every **batch** (a group of about 500 functions). It follows the **MAPE-K** loop:

1. **Monitor** — measure, **without the answers**: (a) what share of values are missing; (b) a "noise signal":
   how much more the numbers jump around than in the training data.
2. **Analyze** — put the batch into a **band**: clean, low, mid or high damage. The borders were set on validation data:
   missing 2.5% / 7.5% / 15%; noise signal 0.38 / 1.17 / 2.37.
3. **Plan** — look up, for that band, which model has the highest score S(m) (Part 4.4) and that band's best threshold.
4. **Execute** — run that model on the batch. If the band or model changed, write an **event** into the log:
   *trigger* (what changed), *previous state*, *action*, *new state*, *outcome*.
5. **Knowledge** — keep the settings, the data version (file fingerprints, SHA-256) and the history of events.

The controller's choices: clean → RF, missing:low → RF, missing:mid → RF, missing:high → RF, noise:low → RF, noise:mid → NN, noise:high → NN.
In words: **Random Forest** for clean data and any missing values; the **new neural network** for medium and high noise.

### 4.4 The formula S(m) with a worked example

**S(m) = a·F1(m) + b·R(m) + c·E(m)**, with a, b, c ≥ 0 and a + b + c = 1.

- **F1(m)** — how good model m is (macro F1 on val-A for that band).
- **R(m)** — **robustness**: what share of its clean-data quality the model keeps (F1 in band ÷ F1 on clean data).
- **E(m)** — **efficiency**: speed (we use log10 of functions per second, because speeds differ by a factor of hundreds).
- Each of the three is rescaled to 0…1 between the four models (worst = 0, best = 1), so they can be added.
- The weights were **not** picked by hand: we tried all 66 combinations (step 0.1) on val-B and kept the best:
  **a = 0.6, b = 0.2, c = 0.2**.

**Worked example — band "noise: mid" (about 10% noisy values):**

| Model | F1 (raw) | R (raw) | F1 0…1 | R 0…1 | E 0…1 | a·F1 | b·R | c·E | **S** |
|---|---|---|---|---|---|---|---|---|---|
| RF | 0.5923 | 0.9598 | 1.000 | 0.576 | 0.686 | 0.600 | 0.115 | 0.137 | **0.852** |
| SVM | 0.5427 | 0.9107 | 0.312 | 0.000 | 0.000 | 0.187 | 0.000 | 0.000 | **0.187** |
| MLP | 0.5202 | 0.9424 | 0.000 | 0.372 | 0.991 | 0.000 | 0.074 | 0.198 | **0.273** |
| NN (new) | 0.5783 | 0.9960 | 0.806 | 1.000 | 1.000 | 0.484 | 0.200 | 0.200 | **0.883** |

RF is slightly more accurate here, but the new NN keeps more of its quality under noise (R) and is faster (E),
so its total S is higher and the controller picks the **NN**. On clean data RF wins (S = 0.937 vs 0.664 for the NN).

---

## Part 5. Results (test set, looked at once)

### 5.1 The main comparison

"Found" = vulnerable functions correctly flagged (out of 119). "False alarms" = safe functions flagged by mistake.

| Situation | Policy | Macro F1 | Found | Missed | False alarms |
|---|---|---|---|---|---|
| Clean data | fixed model (RF) | 0.573 | 27 | 92 | 163 |
| Clean data | new NN alone | 0.551 | 52 | 67 | 460 |
| Clean data | controller | 0.573 | 27 | 92 | 163 |
| 10% noise | fixed model (RF) | **0.493** | **0** | 119 | 0 |
| 10% noise | new NN alone | 0.550 | 48 | 71 | 433 |
| 10% noise | controller | **0.552** | **32** | 87 | 284 |
| 10% missing | fixed model (RF) | 0.575 | 24 | 95 | 130 |
| 10% missing | new NN alone | 0.567 | 42 | 77 | 310 |
| 10% missing | controller | 0.573 | 33 | 86 | 216 |

### 5.2 What this means

- **With noise, the fixed model breaks completely.** At 10% noise it flags **nothing**: found 0, macro F1
  0.493 — the same as the "always safe" model. Nobody would notice, because the system still "runs".
- **The controller notices and switches** to the new NN. It finds 32 vulnerable functions and reaches macro F1
  0.552: **+5.89 percentage points**, and it **recovers 74.0%** of the lost quality.
  Missed vulnerable functions drop by 26.89%. It is also faster here (87.41% less time), because the NN is faster than RF.
- **With missing values there is almost nothing to fix.** Filling holes with the average works well for RF, so its quality
  hardly changes (0.575 at 10% missing vs 0.573 clean). The controller is -0.27 points vs the fixed model
  at 10% and +1.00 points at 20% missing (0.562 → 0.572).
- **Trade-off between "found" and "false alarms".** A model that flags more functions finds more bugs but also raises more
  false alarms. Macro F1 balances both; the NN alone finds more but raises far more false alarms.
- **Compared with the midterm:** the fine-tuned CodeBERT found 64 of 119 on clean data (macro F1 0.601).
  It stays the strongest model on clean data, but it cannot be used in this experiment (it reads code, not the 768 numbers).
  The endterm is about **staying reliable when data get worse**, not about beating the midterm on clean data.

**Hypothesis** (from the report): "with 10% damaged values, the controller beats the fixed model and recovers at least 50%
of its loss". **Noise: confirmed** (recovery 74.0%). **Missing values: not confirmed** — the fixed model did not lose
quality, so there was nothing to recover. Both outcomes are reported.

### 5.3 The acceptance test ("replay")

The assignment asks to replay **clean → 10% damaged → clean** batches. We used 9 test batches: 1–3 clean, 4–6 damaged,
7–9 clean, the same batches for every policy.

- The controller switched **automatically** at batch 4 (into the damaged band) and back at batch 7:
  2 events in the missing-value replay, 2 in the noise replay.
- During the noisy batches: fixed model macro F1 0.493, new NN alone 0.557, controller 0.579.
- During the missing-value batches: fixed model 0.551, controller 0.554.
- Every event is in `results/adaptation_log.jsonl`, and `python demo.py --kind noise` shows it live.

### 5.4 Checks of the model (7 of 7 passed)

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
| Independent train / validation / test; preprocessing fitted on train only; duplicate and target leakage checks | val split into val-A / val-B; imputer and scaler fitted on train; 51 leaked rows removed from train | `results/data_quality.json`, report §2 |
| Compare corrected baseline, new method alone, adaptive policy on identical batches | fixed RF vs new NN vs controller, same seeds | report Tables 1–2 |
| Rules selected on validation, never on test labels | thresholds and bands on val-A, weights on val-B; test read once | check "test labels read once" |
| At least two metrics, one visualisation, limitations | accuracy, precision, recall, macro F1, recovery, time, number of switches; 5 figures | report §4, §6 |
| Reuse AdaptiveController; reproduce the static baseline | no controller existed in the midterm → written from scratch (stated openly); static baseline = best model on clean val-A | `src/controller.py` |
| New neural network with a training-fitted scaler | PyTorch NN | `src/models.py` |
| 5/10/20% missing or noisy values with fixed seeds, labels unchanged | both kinds | `src/degrade.py` |
| Multi-criteria score, normalised components, weights fixed on validation | S(m), min-max, grid on val-B | Part 4.4 above |
| Monitor missing-feature rate per batch, switch automatically when the band changes | Monitor / Analyze / Plan / Execute / Knowledge | `results/adaptation_log.jsonl` |
| Acceptance experiment: clean, 10% degraded, clean | replay with switches and recovery | report Figure 2, `demo.py` |
| Three model checks, one adaptation event with five fields | 7 checks, 7 pass | `results/tests.json` |
| Formulas: absolute / relative F1 improvement, missed-defect reduction, latency reduction, recovery | all computed | report Table 3 |
| Code, notebook with output, repository, environment, README; short report 2–4 pages | all present; report is 4 pages | repository |

---

## Part 7. Common misreadings of our numbers

- **"Macro F1 0.55–0.58 is low."** Macro F1 is the average of the F1 for "safe" (close to 1) and the F1 for "vulnerable"
  (low, because vulnerable functions are rare and hard). The floor is 0.493 (the "always safe" model).
  The research paper behind the dataset reports similar difficulty.
- **"Accuracy 97.4% for the fixed model at 10% noise is good."** No: at that point it flags nothing and misses all 119
  vulnerable functions. High accuracy here only means "almost everything is safe".
- **"The controller is worse at 10% missing, so the project failed."** No: the goal is to measure when switching helps.
  It helps a lot with noise and is not needed with missing values — that is a useful finding for an organisation.
- **"The midterm model was better (0.601), so the endterm went backwards."** The midterm model works on clean code only.
  The endterm question is different: what happens when the input data are damaged.
- **"SVM was best on clean test (0.593), why not use it?"** Choosing a model by test results is cheating. We choose on
  validation, where RF was best. SVM is also about 2405.5 ms per 1000 functions — far slower.
- **"Were the weights chosen by hand?"** No: by search on val-B. 12 of 66 weight choices are almost equally good,
  so the exact weights are not unique, but the chosen models stay the same (checked by a second full run).

---

## Part 8. Who presents what

- **Akhmetov** (slides 1–4): the problem, the research gap and hypothesis, the data and the leakage check.
- **Nurbulatuly Tamirlan** (slides 5–7): the damage simulation, the four models, the controller and the formula S(m).
- **Nurmagambetov** (slides 8–12): the results, the acceptance replay, the checks, the live demo, the limitations.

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
| Class imbalance | one answer is much rarer than the other (here about 1 : 38) |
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

- [1] R. M. O. Cruz, R. Sabourin, G. D. C. Cavalcanti. Dynamic classifier selection: Recent advances and perspectives. Information Fusion 41 (2018) 195–216.
- [2] S. Rabanser, S. Günnemann, Z. C. Lipton. Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. NeurIPS 32 (2019) 1396–1408. arXiv:1810.11953.
- [3] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. A survey on concept drift adaptation. ACM Computing Surveys 46(4), article 44 (2014). doi:10.1145/2523813.
- [4] Dataset and midterm basis: Shestov et al. Finetuning Large Language Models for Vulnerability Detection. IEEE Access (2025), doi:10.1109/ACCESS.2025.3546700 (arXiv:2401.17010); Feng et al. CodeBERT, Findings of EMNLP (2020).

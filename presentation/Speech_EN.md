# Speech — Endterm II, Group 1 (10 minutes)

Speakers: Akhmetov (slides 1–4) → Nurbulatuly Tamirlan (slides 5–7) → Nurmagambetov (slides 8–12). About 3:20 each.

## Slide 1 — Akhmetov — target 35 s (68 words)

Good morning. We are Group 1: Akhmetov, Nurbulatuly Tamirlan and Nurmagambetov. In the midterm we detected vulnerable Java functions with CodeBERT. Today we show what happens when the input data get worse, and how a controller can choose the right model automatically. Our short answer: under noisy features the fixed model falls to 0.493 macro F1, which is the level of always saying 'safe'. The controller keeps 0.552.

## Slide 2 — Akhmetov — target 55 s (96 words)

In the midterm we had one model and clean data. In a real organisation data degrade. An embedding service can fail and leave missing values, or an upstream step can corrupt values. A fixed model does not notice this. It keeps running and its quality silently drops. Our goal was to measure data quality for every batch, without labels, and switch to the model that was validated for that quality. We reused the midterm warehouse, its splits and its CodeBERT embeddings, and we added a new neural network, the controller and a set of model tests.

## Slide 3 — Akhmetov — target 55 s (85 words)

We looked at three lines of research. Dynamic classifier selection chooses a model by its competence, but only for accuracy, with no cost and no quality signal. Shift detection can detect damaged data without labels, but it does not choose a model. Concept-drift adaptation mostly needs new labels and retraining. So the gap is a label-free, quality-aware switch that weighs quality, robustness and cost together. Our hypothesis: with 10% damaged features, the controller beats the static model and recovers at least half of its loss.

## Slide 4 — Akhmetov — target 55 s (104 words)

The data are the X1 with P3 set. We kept the original split. Train has 13,161 functions. Validation is split in two halves: val-A for scores and thresholds, val-B as the separate stream for the weights. Test has 4,576 functions and its labels are read once. We also found something new: 51 train rows had exactly the same embedding as a validation or test row, because long functions are cut at 512 tokens. We removed them from train only. Then we damage 5, 10 or 20 percent of the feature values, as missing or noisy, with fixed seeds. Now Nurbulatuly Tamirlan explains the method.

## Slide 5 — Nurbulatuly Tamirlan — target 60 s (97 words)

Thank you. Our pool has four models on the same 768 features: Random Forest, SVM, the MLPClassifier from the midterm, and the new method, a PyTorch network with two hidden layers, dropout and a class-weighted loss. The midterm already used MLPClassifier, so we needed a method that was not tested before. Every model fills missing values with the training mean and uses a scaler fitted on train only. Look at the inference times: the SVM is much slower than the others, and this matters for our score. The whole experiment ran in 4.0 minutes on a CPU.

## Slide 6 — Nurbulatuly Tamirlan — target 70 s (106 words)

The controller is a MAPE-K loop. Monitor: for each batch it measures the missing rate and a noise signal, the batch variance compared with the training variance. It uses no labels. Analyze: it maps the signal to a band: clean, low, mid or high. The band edges come from validation. Plan: it chooses the model with the highest score for that band, together with that band's threshold. Execute: it scores the batch and, if the state changed, it logs an event with the trigger, the previous state, the action, the new state and the outcome. Knowledge: it keeps the configuration, the data version and the history.

## Slide 7 — Nurbulatuly Tamirlan — target 70 s (109 words)

The score is S of m equals a times F1 plus b times R plus c times E. F1 is macro F1 on val-A in that band. R is robustness, the share of clean F1 that the model keeps. E is efficiency, the logarithm of its speed. Each part is normalised between the models. We did not pick the weights by hand: we tried all 66 combinations on val-B and kept the best, a equals 0.6, b equals 0.2, c equals 0.2. The heat map shows the result: Random Forest for clean data and missing values, the new network for medium and high noise. Now Nurmagambetov shows the results.

## Slide 8 — Nurmagambetov — target 50 s (64 words)

Thank you. This chart shows test macro F1 when more cells are damaged. On the left, missing values: mean imputation protects the Random Forest, so the controller adds little; it clearly helps only at 20 percent. On the right, noise: the fixed model drops to 0.493, the majority level. The controller switches to the new network and stays at 0.552 at 10 percent noise.

## Slide 9 — Nurmagambetov — target 45 s (58 words)

Here are the formulas from the assignment at 10 percent damage. With noise, the absolute F1 gain is 5.89 percentage points and the recovery is 74.0%. The fixed model misses 119 of 119 vulnerable functions; the controller misses 87. With missing values, the fixed model lost nothing, so recovery is not defined, and the controller is slightly lower.

## Slide 10 — Nurmagambetov — target 40 s (53 words)

This is the acceptance experiment: three clean batches, three damaged, three clean, the same batches for every policy. The controller switched at batch 4 and switched back at batch 7, with no human action. In the noise replay the damaged phase goes from 0.493 for the fixed model to 0.579 for the controller.

## Slide 11 — Nurmagambetov — target 30 s (35 words)

We ran 7 checks: functional validity, inference performance, data quality, reproducibility and test-label discipline. All pass. Now a short live demo: you will see the signals, the band, the chosen model and each adaptation event.

## Slide 12 — Nurmagambetov — target 35 s (59 words)

To conclude: the hypothesis holds for noise, but not for missing values. The value for an organisation is that data quality becomes an automatic and logged decision, with no retraining. Limitations: few vulnerable examples, simulated damage, and an SVM that was better on clean test than the model we selected. Thank you; we are happy to answer your questions.

## Timing

- Akhmetov: 200 s
- Nurbulatuly Tamirlan: 200 s
- Nurmagambetov: 200 s
- total: 600 s

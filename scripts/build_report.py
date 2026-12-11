"""Build report/Endterm_Report_Group1.docx and .pdf (short report, 2-4 pages) from results/.

    python scripts/build_report.py
"""
import sys
from pathlib import Path

from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_helpers import bullets, figure, new_document, para, table, to_pdf  # noqa: E402
from facts import FIG, MEMBERS, REFERENCES, ROOT, f3, facts  # noqa: E402

OUT = ROOT / "report" / "Endterm_Report_Group1.docx"
POL = [("majority_baseline", "Majority"), ("static_baseline", "Static (RF)"),
       ("new_method_alone", "New NN alone"), ("adaptive", "Adaptive")]


def pct(v):
    return "n/a (no loss)" if v is None else f"{v:.1f}%"


def build():
    F = facts()
    M, sw, imp = F["M"], F["sw"], F["imp"]
    w = F["w"]
    doc = new_document(base_size=10)
    for st in ("Heading 1", "Heading 2"):
        doc.styles[st].paragraph_format.space_before = Pt(8)
        doc.styles[st].paragraph_format.space_after = Pt(3)
    doc.styles["Normal"].paragraph_format.space_after = Pt(3)

    t = doc.add_paragraph()
    r = t.add_run("Multi-criteria adaptive model selection under data degradation")
    r.bold, r.font.size = True, Pt(16)
    para(doc, f"MoOD Endterm II 2026 · Group 1 · {MEMBERS['A']}, {MEMBERS['T']}, {MEMBERS['N']} · "
              f"Repository: {F['repo']}", size=9)

    # ------------------------------------------------------------------ 1
    doc.add_heading("1. Research gap and hypothesis", 1)
    para(doc, "Dynamic classifier selection picks a model per input from its competence on labelled "
              "validation regions, but it optimises accuracy only and ignores resource cost [1]. Shift-detection "
              "work shows that label-free two-sample tests detect degraded inputs reliably, but it does not say which "
              "model should then be used [2]. Concept-drift adaptation mostly relies on new labels and retraining [3]. "
              "**Gap:** an organisation that screens code with several pre-validated models needs a *label-free*, "
              "*quality-aware* switch that weighs quality, robustness and cost together, with no retraining. Our "
              "midterm system (CodeBERT features, Java functions [4]) had one fixed model.")
    para(doc, "**Hypothesis H.** On held-out test batches with 10% degraded feature values, the controller that "
              "maximises S(m) reaches a higher macro F1 than the static model chosen on clean validation data, and "
              "recovers at least 50% of the static model's F1 loss.")

    # ------------------------------------------------------------------ 2
    doc.add_heading("2. Data and preprocessing", 1)
    dv = __import__("json").loads((ROOT / "data" / "data_version.json").read_text())["dataset"]
    p = F["parts"]
    bullets(doc, [
        f"**Dataset:** {dv['name']}, https://github.com/rmusab/vul-llm-finetune/tree/main/Datasets/with_p3 "
        f"({dv['version']}). Licence: {dv['licence']}.",
        "**Features:** 768-dimensional frozen CodeBERT embeddings (mean of the last layer, at most 512 tokens) "
        "from the midterm. Label = vulnerable (1) / not vulnerable (0). Label, CWE, commit and P1/P2/P3 part are "
        "never predictors. Data dictionary: README.",
        f"**Partitions (original split kept):** train {p['train']['n']:,} ({p['train']['n_vulnerable']} vulnerable), "
        f"val-A {p['valA']['n']:,} ({p['valA']['n_vulnerable']}), val-B {p['valB']['n']:,} ({p['valB']['n_vulnerable']}), "
        f"test {p['test']['n']:,} ({p['test']['n_vulnerable']}). Val is split 50/50 with stratification and seed 42: "
        "val-A gives scores, thresholds and band edges; val-B is the separate adaptation stream for the weights.",
        f"**Leakage check (new):** code hashes do not overlap, but {F['n_removed']} train rows had an embedding "
        "*identical* to a val/test row (functions longer than 512 tokens that share their first 512 tokens). They "
        "were removed from train only. Imputer and scaler are fitted on train only.",
        "**Degradation:** 5/10/20% of cells set to missing (then filled with the training mean) or given Gaussian "
        "noise (std = 4.0 × the training std of that feature), with fixed seeds per partition and batch. "
        "Labels are never changed.",
    ])

    # ------------------------------------------------------------------ 3
    doc.add_heading("3. Method", 1)
    rows = [["Model", "Role", "Fit (s)", "ms / 1000 rows"]]
    for k, v in F["models"].items():
        rows.append([v["name"], "new method" if k == "nn" else "pool", f"{v['fit_seconds']:.1f}",
                     f"{v['latency_ms_per_1000']:.1f}"])
    table(doc, rows, widths=[5.5, 2.6, 2.0, 3.0], size=8.5)
    para(doc, "**New method:** PyTorch network 768→256→64→1 (ReLU, dropout 0.3), class-weighted BCE loss, AdamW, "
              "early stopping on val-A ROC-AUC, training-fitted scaler. The midterm used sklearn's MLPClassifier, so "
              "it stays in the pool as the previous result.")
    para(doc, "**Controller (MAPE-K).** *Monitor:* for every batch of about 500 functions, measure the missing-feature "
              "rate and a noise signal (mean of batch variance / training variance − 1), with no labels. *Analyze:* map "
              "each signal to a band, clean / low / mid / high. Missing edges are 2.5%, 7.5% and 15%; noise edges "
              f"{', '.join(f'{e:.2f}' for e in M['band_edges']['noise'])} are the midpoints of the val-A medians. "
              "*Plan:* choose")
    para(doc, "S(m) = a·F1(m) + b·R(m) + c·E(m),   a, b, c ≥ 0,  a + b + c = 1", align="center")
    para(doc, "Here F1 is macro F1 on val-A in that band, R = F1(band) / F1(clean) is retained F1, and E is "
              "log10 of throughput (rows per second; the models differ by orders of magnitude, and on a linear scale timer noise changed the selection). Each component is min-max normalised across models within the band. The band's "
              "F1-optimal val-A threshold is used. *Execute:* score the batch and log an event when the state changes. "
              "*Knowledge:* configuration, data-version hashes, score table and event history (`knowledge_*.json`). "
              f"The weights were fixed by grid search (step 0.1, {w['n_grid']} triples) on val-B, giving "
              f"**a = {w['a']}, b = {w['b']}, c = {w['c']}** (val-B mean macro F1 {w['valB_mean_macro_f1']:.4f}). "
              f"Static baseline = the best model on clean val-A ({F['static']}), with adaptation disabled.")

    # ------------------------------------------------------------------ 4
    doc.add_heading("4. Results (test set, read once)", 1)
    conds = list(sw.keys())
    rows = [["Condition"] + [n for _, n in POL] + ["Recovery"]]
    for c in conds:
        rows.append([c.replace("_", " ") + ("%" if c != "clean" else "")] +
                    [f3(sw[c][k]["macro_f1"]) for k, _ in POL] + [pct(imp[c]["recovery_pct"])])
    para(doc, "**Table 1.** Macro F1 on identical degraded test sets. Recovery = (F1_adapted − F1_degraded) / "
              "(F1_original − F1_degraded) for the static model, defined only when degradation caused a loss.", size=9)
    table(doc, rows, widths=[2.8, 2.0, 2.2, 2.6, 2.0, 2.6], size=8.5)
    figure(doc, FIG / "test_f1_vs_degradation.png", 15.5,
           "Figure 1. Test macro F1 against the share of degraded cells. The grey lines are the other pool models.")

    rows = [["Condition / policy", "Accuracy", "Precision", "Recall", "Macro F1", "Missed (FN)", "ms / 1000"]]
    for c in ("clean", "missing_10", "noise_10"):
        for k, n in POL[1:]:
            v = sw[c][k]
            rows.append([f"{c.replace('_', ' ')} · {n}", f3(v["accuracy"]), f3(v["precision"]), f3(v["recall"]),
                         f3(v["macro_f1"]), str(v["fn"]), f"{v['ms_per_1000']:.1f}"])
    para(doc, "**Table 2.** All metrics at 0% and 10% degradation (the vulnerable class is positive; "
              f"{p['test']['n_vulnerable']} vulnerable test functions). Inference time is measured on the same batches.", size=9)
    table(doc, rows, widths=[4.6, 1.7, 1.8, 1.5, 1.7, 1.8, 1.8], size=8)

    q = [["Measure (10% degradation)", "missing 10%", "noise 10%"]]
    for key, name, fmt in (("abs_f1_improvement_pp", "Absolute F1 improvement (pp)", "{:+.2f}"),
                           ("rel_f1_improvement_pct", "Relative F1 improvement", "{:+.2f}%"),
                           ("missed_defect_reduction_pct", "Missed-defect reduction", "{:.2f}%"),
                           ("latency_reduction_pct", "Latency reduction", "{:.2f}%"),
                           ("recovery_pct", "Recovery", None)):
        q.append([name] + [pct(imp[c][key]) if fmt is None else fmt.format(imp[c][key])
                           for c in ("missing_10", "noise_10")])
    para(doc, "**Table 3.** Adaptive controller compared with the static baseline (spec formulas 1–5).", size=9)
    table(doc, q, widths=[6.0, 3.0, 3.0], size=8.5)

    rp = M["replay"]
    para(doc, f"**Acceptance experiment.** Nine test batches were replayed (clean ×3 → 10% degraded ×3 → clean ×3), "
              f"identical for every policy. The controller made {F['replay_events']['missing']} adaptation events in the "
              f"missing replay and {F['replay_events']['noise']} in the noise replay: it entered the degraded band at batch 4 "
              f"and returned to clean at batch 7. Degraded-phase macro F1 was: missing, static "
              f"{F['replay']['missing']['static_baseline']} / new NN {F['replay']['missing']['new_method_alone']} / "
              f"adaptive {F['replay']['missing']['adaptive']}; noise, static {F['replay']['noise']['static_baseline']} / "
              f"new NN {F['replay']['noise']['new_method_alone']} / adaptive {F['replay']['noise']['adaptive']}. "
              f"After the return to clean, the controller is identical to the static model (macro F1 "
              f"{F['replay_clean']['noise']['adaptive:clean_after']}). Each event records trigger, previous state, "
              "action, new state and outcome (`adaptation_log.jsonl`).")
    figure(doc, FIG / "replay_timeline.png", 15.5,
           "Figure 2. Acceptance replay, macro F1 per batch. Shaded = 10% degraded batches; the bottom row is the "
           "controller's model.")
    mid = F["mid"]
    para(doc, f"**Midterm reference (clean test only).** Fine-tuned CodeBERT had macro F1 {f3(mid['codebert_finetune']['macro_f1'])} "
              f"and frozen CodeBERT + MLP {f3(mid['frozen_mlp']['macro_f1'])}. CodeBERT reads raw code, so it cannot be "
              "given degraded feature vectors; it is not part of the pool.")

    # ------------------------------------------------------------------ 5
    doc.add_heading("5. Model testing and hypothesis outcome", 1)
    bullets(doc, [f"**{'PASS' if t['passed'] else 'FAIL'}:** {t['check']}. {t['detail']}." for t in F["tests"]])
    n10, m10 = imp["noise_10"], imp["missing_10"]
    para(doc, f"**H under noise: supported.** At 10% noise the static model fell to the majority-class level "
              f"({F['n10']['static_baseline']}). The controller switched to the new NN and its band threshold, reaching "
              f"{F['n10']['adaptive']} ({n10['abs_f1_improvement_pp']:+.2f} pp, recovery {pct(n10['recovery_pct'])}). "
              f"**H under missing values: not supported.** Mean imputation left the static RF almost unchanged at 10% "
              f"missing (macro F1 {F['mf']('missing_10', 'static_baseline')} vs {F['clean']['static_baseline']} clean), so recovery is undefined and the controller was "
              f"{m10['abs_f1_improvement_pp']:+.2f} pp versus static. A clear gain appears only at 20% missing "
              f"({imp['missing_20']['abs_f1_improvement_pp']:+.2f} pp).")

    # ------------------------------------------------------------------ 6
    doc.add_heading("6. Value for organisational data management and limitations", 1)
    para(doc, "The controller turns data quality into an operational decision: batch-level quality indicators are "
              "measured, logged and acted on automatically. Every switch leaves an audit record with the data version, "
              "which supports governance and lineage. It uses only pre-validated models, so there is no retraining in "
              "production and no need for fresh labels.")
    bullets(doc, [
        "Small positive class (65 per val half, 119 in test): differences of about 1 pp are within noise; per-batch "
        "F1 (about 13 vulnerable functions per batch) varies strongly.",
        f"Selection is only as good as validation. RF was best on clean val-A, but SVM was better on clean test "
        f"({F['clean']['fixed_svm']} vs {F['clean']['static_baseline']}). SVM is also far slower, which E penalises.",
        "Degradation is simulated on embedding features (missing/noisy cells), not on real source-code corruption. "
        "The noise strength 4.0 × std was set on validation data.",
        f"The val-B objective is flat near its optimum: {w['n_within_0.001_of_best']} of {w['n_grid']} weight triples "
        "are within 0.001 of the best, so the exact weights are not unique. A second full run (`results/repeat/`) "
        "chose the same weights and models and gave identical test macro F1. An earlier run with linear E flipped "
        "the selection because of timer noise; its log is kept.",
        "The controller is reactive per batch; mixed degradations and gradual drift were not tested. "
        "Absolute F1 stays low on this 1:38 data, as in the midterm.",
    ])

    doc.add_heading("References", 1)
    for ref in REFERENCES:
        para(doc, ref, size=8.5)

    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    pdf = to_pdf(OUT)
    print("wrote", OUT.name, pdf.name)


if __name__ == "__main__":
    build()

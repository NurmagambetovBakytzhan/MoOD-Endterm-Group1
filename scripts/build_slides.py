"""Build presentation/Endterm_Group1.pptx and .pdf (16:9, 10-minute defense, 3 speakers).

    python scripts/build_slides.py
"""
import sys
from pathlib import Path

from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck import GREEN, GREY, NAVY, RED, Deck  # noqa: E402
from docx_helpers import to_pdf  # noqa: E402
from facts import FIG, MEMBERS, ROOT, f3, facts  # noqa: E402

OUT = ROOT / "presentation" / "Endterm_Group1.pptx"
A, T, N = MEMBERS["A"], MEMBERS["T"], MEMBERS["N"]
I = Inches
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)


def box(d, s, x, y, w, h, lines, fill=LIGHT, size=15, color=None, bold=False):
    shp = s.shapes.add_shape(1, I(x), I(y), I(w), I(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    d.text(s, I(x + 0.12), I(y + 0.08), I(w - 0.24), I(h - 0.1), lines, size, color, bold)
    return shp


def build():
    F = facts()
    M, sw, imp, w = F["M"], F["sw"], F["imp"], F["w"]
    d = Deck()

    # 1 Title
    s = d.slide(None, A)
    d.text(s, I(0.8), I(1.2), I(11.7), I(1.6), ["Multi-criteria adaptive model selection", "under data degradation"],
           40, NAVY, True)
    d.text(s, I(0.8), I(3.0), I(11.7), I(0.6),
           "S(m) = a·F1(m) + b·R(m) + c·E(m)  ·  Java vulnerability detection on CodeBERT features", 20, GREY)
    d.text(s, I(0.8), I(3.8), I(11.7), I(0.6), f"Group 1 — {A} · {T} · {N}  ·  MoOD Endterm II 2026", 20, bold=True)
    box(d, s, 0.8, 4.8, 11.7, 1.5, [
        f"**Result:** under 10% noisy features the fixed model falls to {F['n10']['static_baseline']} macro F1 "
        f"(majority level); the controller switches automatically and keeps {F['n10']['adaptive']}.",
        f"Under missing values the fixed model barely suffers, so the controller adds little; we report both."], size=16)

    # 2 Problem
    s = d.slide("From midterm to endterm: one fixed model is fragile", A)
    d.text(s, I(0.6), I(1.4), I(6.2), I(4.8), [
        "**Midterm I:** CodeBERT detects vulnerable Java functions; one model, clean data.",
        "**In an organisation**, input data degrade: an embedding service fails (missing values) or upstream "
        "processing corrupts values (noise).",
        "A fixed model does not notice. It keeps running and its quality silently drops.",
        "**Endterm goal:** measure data quality per batch, without labels, and switch to the model that was "
        "validated for that quality band."], 18)
    box(d, s, 7.2, 1.5, 5.5, 4.4, [
        "**What is reused**",
        "• the midterm warehouse and splits",
        "• 768-number frozen CodeBERT embeddings",
        "• the midterm MLPClassifier (now one pool model)",
        "**What is new**",
        "• PyTorch NN (the new method)",
        "• AdaptiveController (MAPE-K)",
        "• degradation simulator, model tests"], size=16)

    # 3 Gap + hypothesis
    s = d.slide("Research gap and hypothesis", A)
    rows = [["Publication", "What it does", "What is missing for us"],
            ["[1] Cruz et al. 2018, Information Fusion", "dynamic classifier selection by competence",
             "accuracy only, no cost, no quality signal"],
            ["[2] Rabanser et al. 2019, NeurIPS", "label-free detection of dataset shift",
             "detects, but does not choose a model"],
            ["[3] Gama et al. 2014, ACM Comp. Surveys", "concept-drift adaptation",
             "mostly needs new labels and retraining"]]
    d.table(s, rows, I(0.6), I(1.4), I(12.1), I(2.2), 14, col_w=[4.0, 4.0, 4.1])
    box(d, s, 0.6, 4.2, 12.1, 1.9, [
        "**Hypothesis H:** on test batches with 10% degraded feature values, the controller that maximises S(m) "
        "reaches a higher macro F1 than the static model chosen on clean validation data, and recovers at least 50% "
        "of the static model's F1 loss."], fill=RGBColor(0xDC, 0xE8, 0xF7), size=18)

    # 4 Data
    s = d.slide("Data: original split, two validation halves, leakage removed from train only", A)
    p = F["parts"]
    rows = [["Partition", "Functions", "Vulnerable", "Used for"],
            ["train", f"{p['train']['n']:,}", str(p['train']['n_vulnerable']), "fitting models, imputer, scaler"],
            ["val-A", f"{p['valA']['n']:,}", str(p['valA']['n_vulnerable']), "F1, R, thresholds, band edges"],
            ["val-B", f"{p['valB']['n']:,}", str(p['valB']['n_vulnerable']), "adaptation stream: weights a, b, c"],
            ["test", f"{p['test']['n']:,}", str(p['test']['n_vulnerable']), "final comparison, labels read once"]]
    d.table(s, rows, I(0.6), I(1.4), I(7.4), I(2.6), 15, col_w=[1.4, 1.6, 1.6, 2.8])
    d.text(s, I(8.3), I(1.4), I(4.5), I(4.8), [
        "**Dataset:** X₁ with P₃ (rmusab/vul-llm-finetune), academic use.",
        f"**New finding:** {F['n_removed']} train rows had an embedding identical to a val/test row (truncation at "
        "512 tokens). Removed from train only.",
        "**Degradation (fixed seeds, labels unchanged):** 5/10/20% of cells missing (training-mean fill) or noisy "
        "(Gaussian, std = 4.0 × training std)."], 16)

    # 5 Pool
    s = d.slide("The model pool: four models, all on the same features", T)
    rows = [["Model", "Role", "Fit (s)", "ms / 1000 rows", "clean val-A macro F1"]]
    for k, v in F["models"].items():
        rows.append([v["name"], "NEW METHOD" if k == "nn" else "pool", f"{v['fit_seconds']:.1f}",
                     f"{v['latency_ms_per_1000']:.1f}", f3(M["valA_table"]["clean"][k]["f1"])])
    d.table(s, rows, I(0.6), I(1.4), I(12.1), I(2.6), 15, col_w=[3.8, 2.0, 1.6, 2.2, 2.5], highlight_row=4)
    d.text(s, I(0.6), I(4.4), I(12.1), I(2.2), [
        "**New method:** PyTorch network 768 → 256 → 64 → 1, dropout 0.3, class-weighted loss, early stopping on "
        "val-A ROC-AUC, scaler fitted on train only. The midterm already used MLPClassifier, so we needed a new one.",
        f"Total CPU run including all experiments: {F['run_s'] / 60:.1f} minutes."], 17)

    # 6 MAPE-K
    s = d.slide("The AdaptiveController: a MAPE-K loop on every batch", T)
    steps = [("Monitor", "missing rate +\nnoise signal\n(no labels)"), ("Analyze", "signal → band\nclean / low /\nmid / high"),
             ("Plan", "argmax S(m)\nfor the band\n+ its threshold"), ("Execute", "score batch,\nlog event if\nstate changes"),
             ("Knowledge", "config, data\nversion, table,\nevent history")]
    for i, (h, body) in enumerate(steps):
        x = 0.6 + i * 2.5
        box(d, s, x, 1.6, 2.2, 2.4, [f"**{h}**"] + body.split("\n"),
            fill=RGBColor(0xDC, 0xE8, 0xF7) if i < 4 else LIGHT, size=15)
        if i < 4:
            d.text(s, I(x + 2.17), I(2.5), I(0.4), I(0.5), "→", 22, NAVY, True)
    edges = M["band_edges"]["noise"]
    d.text(s, I(0.6), I(4.4), I(12.1), I(2.2), [
        "**Band edges from validation:** missing 2.5% / 7.5% / 15%; noise signal "
        f"{edges[0]:.2f} / {edges[1]:.2f} / {edges[2]:.2f} (midpoints of the val-A medians).",
        "Every event stores: **trigger, previous state, action, new state, outcome**."], 17)

    # 7 S(m)
    s = d.slide("Choosing the model: S(m) = a·F1 + b·R + c·E, weights fixed on val-B", T)
    d.image(s, FIG / "selection_scores.png", I(0.5), I(1.3), I(6.9), I(4.9))
    d.text(s, I(7.6), I(1.4), I(5.2), I(4.8), [
        "**F1:** macro F1 on val-A in that band",
        "**R:** retained F1 = F1(band) / F1(clean)",
        "**E:** log10 throughput (higher = faster)",
        "Each component is min-max normalised across models in the band.",
        f"**Weights:** grid search, {w['n_grid']} triples on val-B → **a = {w['a']}, b = {w['b']}, c = {w['c']}**.",
        f"Static baseline = best on clean val-A = {F['static']}."], 17)

    # 8 Results
    s = d.slide(f"Under 10% noise the controller keeps {F['n10']['adaptive']} while the fixed model falls to "
                f"{F['n10']['static_baseline']}", N)
    d.image(s, FIG / "test_f1_vs_degradation.png", I(0.4), I(1.3), I(8.6), I(3.7))
    rows = [["Test macro F1", "Static", "New NN", "Adaptive"]]
    for c in ("clean", "missing_10", "missing_20", "noise_10", "noise_20"):
        rows.append([c.replace("_", " ") + ("%" if c != "clean" else "")] +
                    [f3(sw[c][k]["macro_f1"]) for k in ("static_baseline", "new_method_alone", "adaptive")])
    d.table(s, rows, I(9.2), I(1.4), I(3.6), I(2.8), 13, col_w=[1.35, 0.75, 0.75, 0.75])
    d.text(s, I(0.6), I(5.2), I(12.1), I(1.6), [
        f"Majority baseline (always 'safe'): {F['clean']['majority_baseline']}. Same seeded damage for every policy; "
        "test labels read once.",
        f"Missing values hardly hurt the fixed RF (mean imputation); a clear gain appears only at 20% "
        f"({imp['missing_20']['abs_f1_improvement_pp']:+.2f} pp)."], 16)

    # 9 Quantitative
    s = d.slide("Measured differences at 10% degradation (spec formulas 1–5)", N)
    rows = [["Measure", "missing 10%", "noise 10%"]]

    def pct(v):
        return "n/a (no loss)" if v is None else f"{v:.1f}%"
    for key, name, fmt in (("abs_f1_improvement_pp", "Absolute F1 improvement (pp)", "{:+.2f}"),
                           ("rel_f1_improvement_pct", "Relative F1 improvement", "{:+.2f}%"),
                           ("missed_defect_reduction_pct", "Missed-defect reduction", "{:.2f}%"),
                           ("latency_reduction_pct", "Latency reduction", "{:.2f}%"),
                           ("recovery_pct", "Recovery", None)):
        rows.append([name] + [pct(imp[c][key]) if fmt is None else fmt.format(imp[c][key])
                              for c in ("missing_10", "noise_10")])
    d.table(s, rows, I(0.6), I(1.4), I(7.6), I(3.4), 16, col_w=[3.8, 1.9, 1.9])
    v = sw["noise_10"]
    d.text(s, I(8.5), I(1.4), I(4.3), I(4.8), [
        f"**Noise 10%:** static misses {v['static_baseline']['fn']} of {F['parts']['test']['n_vulnerable']} "
        f"vulnerable functions; adaptive misses {v['adaptive']['fn']}.",
        f"Adaptive recall {f3(v['adaptive']['recall'])}, precision {f3(v['adaptive']['precision'])}, "
        f"accuracy {f3(v['adaptive']['accuracy'])}.",
        "**Missing 10%:** the static model did not lose F1, so recovery is undefined."], 16)

    # 10 Replay
    s = d.slide("Acceptance replay: clean → 10% degraded → clean, switches are automatic", N)
    d.image(s, FIG / "replay_timeline.png", I(0.4), I(1.25), I(8.9), I(4.6))
    d.text(s, I(9.5), I(1.4), I(3.4), I(4.8), [
        f"**Events:** {F['replay_events']['missing']} (missing) + {F['replay_events']['noise']} (noise), "
        "at batch 4 and batch 7.",
        f"**Degraded phase, noise:** static {F['replay']['noise']['static_baseline']} → adaptive "
        f"{F['replay']['noise']['adaptive']}.",
        f"**Missing:** {F['replay']['missing']['static_baseline']} → {F['replay']['missing']['adaptive']}.",
        "Back on clean data it returns to RF."], 15)

    # 11 Tests + demo
    s = d.slide(f"Model testing: {F['tests_passed']} of {F['n_tests']} checks pass, live demo", N)
    rows = [["Check", "Result"]] + [[t["check"], "PASS" if t["passed"] else "FAIL"] for t in F["tests"]]
    d.table(s, rows, I(0.6), I(1.4), I(7.4), I(3.6), 14, col_w=[6.0, 1.4])
    box(d, s, 8.3, 1.4, 4.5, 3.6, ["**Live demo**", "python demo.py --kind noise",
                                   "prints signals, band, model and every adaptation event "
                                   "(trigger, previous state, action, new state, outcome)."], size=15)

    # 12 Conclusion
    s = d.slide("Conclusion and limitations", N)
    d.text(s, I(0.6), I(1.4), I(6.0), I(5.0), [
        "**H supported for noise:** the controller recovers "
        f"{pct(imp['noise_10']['recovery_pct'])} of the lost F1 at 10% noise.",
        "**H not supported for missing values:** mean imputation already protects the RF.",
        "**Value:** data quality becomes an automatic, logged decision; no retraining, no new labels; every "
        "switch is auditable."], 17)
    d.text(s, I(7.0), I(1.4), I(5.8), I(5.0), [
        "**Limitations**",
        "• few positives (119 in test): about 1 pp is noise",
        f"• SVM was better on clean test ({F['clean']['fixed_svm']}) than the selected RF",
        "• simulated degradation of embeddings, not real code corruption",
        "• batch-level reaction only; drift and mixed damage not tested"], 16, GREY)
    d.text(s, I(0.6), I(6.3), I(12.1), I(0.5), "Thank you — questions are welcome.", 18, NAVY, True)

    OUT.parent.mkdir(exist_ok=True)
    d.prs.save(OUT)
    print("wrote", OUT.name, to_pdf(OUT).name)


if __name__ == "__main__":
    build()

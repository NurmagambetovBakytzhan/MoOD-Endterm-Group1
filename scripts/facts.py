"""Every number the documents use, read from results/ and formatted once.

Builders (report, slides, speech, Russian explanation) import F = facts() so a number is
never typed by hand. scripts/check_numbers.py verifies the finished documents.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

MEMBERS = {"A": "Akhmetov", "T": "Nurbulatuly Tamirlan", "N": "Nurmagambetov"}
REPO_URL_FILE = ROOT / "results" / "repo_url.txt"

REFERENCES = [
    "[1] R. M. O. Cruz, R. Sabourin, G. D. C. Cavalcanti. Dynamic classifier selection: Recent advances and "
    "perspectives. Information Fusion 41 (2018) 195–216.",
    "[2] S. Rabanser, S. Günnemann, Z. C. Lipton. Failing Loudly: An Empirical Study of Methods for Detecting "
    "Dataset Shift. NeurIPS 32 (2019) 1396–1408. arXiv:1810.11953.",
    "[3] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. A survey on concept drift adaptation. "
    "ACM Computing Surveys 46(4), article 44 (2014). doi:10.1145/2523813.",
    "[4] Dataset and midterm basis: Shestov et al. Finetuning Large Language Models for Vulnerability Detection. "
    "IEEE Access (2025), doi:10.1109/ACCESS.2025.3546700 (arXiv:2401.17010); Feng et al. CodeBERT, "
    "Findings of EMNLP (2020).",
]


def f3(v):
    return f"{v:.3f}"


def facts():
    M = json.loads((RES / "metrics.json").read_text())
    dq = json.loads((RES / "data_quality.json").read_text())
    tests = json.loads((RES / "tests.json").read_text())
    sw, imp = M["test_sweep"], M["improvement"]
    F = {"M": M, "dq": dq, "tests": tests, "sw": sw, "imp": imp}
    F["repo"] = REPO_URL_FILE.read_text().strip() if REPO_URL_FILE.exists() else "<REPO_URL>"
    F["static"] = M["static_model"].upper()
    F["w"] = M["weights"]
    F["parts"] = M["data"]["partitions"]
    F["n_removed"] = M["data"]["train_rows_removed_leak"]
    F["run_s"] = M["run"]["seconds"]
    F["events"] = M["adaptation_count_total"]
    F["mid"] = M["midterm_reference_test"]
    F["models"] = M["models"]

    def mf(cond, pol):
        return f3(sw[cond][pol]["macro_f1"])
    F["mf"] = mf
    # headline: noise 10% (the acceptance-experiment level) and missing 20%
    F["n10"] = {p: mf("noise_10", p) for p in ("static_baseline", "new_method_alone", "adaptive")}
    F["m20"] = {p: mf("missing_20", p) for p in ("static_baseline", "new_method_alone", "adaptive")}
    F["clean"] = {p: mf("clean", p) for p in ("static_baseline", "new_method_alone", "adaptive",
                                                "majority_baseline", "fixed_svm", "fixed_mlp")}
    F["rec"] = {c: imp[c]["recovery_pct"] for c in imp}
    F["pp"] = {c: imp[c]["abs_f1_improvement_pp"] for c in imp}
    F["rel"] = {c: imp[c]["rel_f1_improvement_pct"] for c in imp}
    F["fnred"] = {c: imp[c]["missed_defect_reduction_pct"] for c in imp}
    F["latred"] = {c: imp[c]["latency_reduction_pct"] for c in imp}
    rp = M["replay"]
    F["replay"] = {k: {p: f3(rp[k]["phases"][p]["degraded"]["macro_f1"])
                       for p in ("static_baseline", "new_method_alone", "adaptive")} for k in rp}
    F["replay_clean"] = {k: {f"{p}:{ph}": f3(rp[k]["phases"][p][ph]["macro_f1"])
                             for p in ("static_baseline", "adaptive") for ph in ("clean_before", "clean_after")}
                         for k in rp}
    F["replay_events"] = {k: rp[k]["adaptation_count"] for k in rp}
    F["n_tests"] = len(tests)
    F["tests_passed"] = sum(t["passed"] for t in tests)
    return F

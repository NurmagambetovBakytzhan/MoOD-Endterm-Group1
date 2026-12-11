"""Write notebooks/Endterm_Group1.ipynb and execute it (outputs stay in the file).

The notebook does not retrain (that is src/experiment.py); it shows the data checks, the
validation table, the weight choice, the test results, runs the five model tests and the
live adaptation demo, so a reader sees real output for every claim.

    python scripts/make_notebook.py
"""
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "Endterm_Group1.ipynb"

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# MoOD Endterm II — Group 1: multi-criteria adaptive model selection\n"
       "Akhmetov · Nurbulatuly Tamirlan · Nurmagambetov\n\n"
       "Controller score: **S(m) = a·F1(m) + b·R(m) + c·E(m)** (macro F1, retained F1, normalised efficiency).\n"
       "Full run: `python src/experiment.py` (writes `results/metrics.json`). This notebook reads its results."),
    code("import json, sys, pandas as pd\nsys.path.insert(0, '../src')\nimport config as C\n"
         "M = json.loads((C.RESULTS / 'metrics.json').read_text())\n"
         "pd.set_option('display.width', 160)\nprint(M['run'])"),
    md("## 1. Data: partitions, leakage and duplicate checks"),
    code("dq = json.loads((C.RESULTS / 'data_quality.json').read_text())\n"
         "print(json.dumps(json.loads((C.DATA / 'data_version.json').read_text())['dataset'], indent=1))\n"
         "pd.DataFrame(dq['partitions']).T"),
    code("{k: dq[k] for k in ['code_hash_overlap', 'feature_row_overlap', "
         "'train_rows_removed_identical_embedding_to_val_or_test', 'max_abs_feature_label_corr_train']}"),
    md("## 2. Model pool: training time and inference time (CPU)"),
    code("pd.DataFrame({k: {x: v[x] for x in ['name', 'fit_seconds', 'latency_ms_per_1000']} "
         "for k, v in M['models'].items()}).T"),
    code("pd.DataFrame(M['models']['nn']['nn_history'])   # new method: early stopping on val-A ROC-AUC"),
    md("## 3. Validation table (val-A): macro F1, retained F1 R, threshold per quality band"),
    code("rows = [{'band': s, 'model': m, **v} for s, t in M['valA_table'].items() for m, v in t.items()]\n"
         "pd.DataFrame(rows).pivot(index='band', columns='model', values='f1')"),
    md("## 4. Weights fixed on the separate validation stream (val-B)"),
    code("print({k: M['weights'][k] for k in ['a', 'b', 'c', 'valB_mean_macro_f1']})\n"
         "print('selection map:', M['weights']['selection_map'])\n"
         "pd.read_csv(C.RESULTS / 'weight_grid.csv').sort_values('valB_mean_macro_f1', ascending=False).head(8)"),
    md("## 5. Test (labels read once): static vs new NN vs adaptive controller, identical degradations"),
    code("pols = ['majority_baseline', 'static_baseline', 'new_method_alone', 'adaptive', 'adaptive_model_only']\n"
         "pd.DataFrame({c: {p: M['test_sweep'][c][p]['macro_f1'] for p in pols} for c in M['test_sweep']}).T"),
    code("pd.DataFrame(M['improvement']).T"),
    md("## 6. Acceptance replay: clean → 10% degraded → clean"),
    code("for kind in ['missing', 'noise']:\n"
         "    r = M['replay'][kind]\n"
         "    print(kind, 'adaptation events:', r['adaptation_count'])\n"
         "    display(pd.DataFrame({p: {ph: v['macro_f1'] for ph, v in r['phases'][p].items()} "
         "for p in r['phases']}))"),
    code("from IPython.display import Image, display\n"
         "for f in ['test_f1_vs_degradation', 'replay_timeline', 'selection_scores', 'inference_time']:\n"
         "    display(Image(filename=str(C.FIGURES / f'{f}.png'), width=760))"),
    md("## 7. Mandatory model testing (5 checks)"),
    code("!cd .. && {sys.executable} src/tests.py"),
    md("## 8. Live adaptation demo (MAPE-K events)"),
    code("!cd .. && {sys.executable} demo.py --kind noise"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NB.parent.mkdir(exist_ok=True)
nbf.write(nb, NB)
subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                "--ExecutePreprocessor.timeout=900", str(NB)], check=True, cwd=NB.parent)
print("executed", NB)

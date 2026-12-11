#!/usr/bin/env bash
# Build submission/MoOD_Group1_Endterm.zip: code, notebook, results, report, slides, speech, RU explanation.
# Leaves out the large regenerable inputs (data/*.npy) and the fitted models (models/).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=submission/MoOD_Group1_Endterm.zip
rm -f "$OUT"
zip -qr "$OUT" README.md requirements.txt environment.yml .gitignore demo.py explanation_ru.md explanation_en.md \
    src/*.py scripts/*.py scripts/*.sh notebooks/Endterm_Group1.ipynb \
    data/meta.csv data/data_version.json \
    results/*.json results/*.jsonl results/*.csv results/figures results/logs \
    report/*.docx report/*.pdf presentation/*.pptx presentation/*.pdf presentation/Speech_EN.* \
    -x "*/__pycache__/*"
unzip -l "$OUT" | tail -1
echo "-> $OUT"

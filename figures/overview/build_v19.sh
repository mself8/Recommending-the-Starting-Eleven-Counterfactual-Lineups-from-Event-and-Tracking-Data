#!/usr/bin/env bash
# Build Figure 1 v19: XeLaTeX -> vector PDF, then a 600 dpi PNG for Word and an SVG (glyphs as outlines).
set -euo pipefail
cd "$(dirname "$0")"
export LANG=C.UTF-8 LC_ALL=C.UTF-8
nice -n 19 xelatex -interaction=nonstopmode -halt-on-error fig1_v19.tex > build_v19.log 2>&1 || { tail -40 build_v19.log; exit 1; }
cp fig1_v19.pdf ../fig1_v19.pdf
nice -n 19 pdftoppm -r 600 -png -singlefile fig1_v19.pdf ../fig1_v19
nice -n 19 pdftocairo -svg fig1_v19.pdf ../fig1_v19.svg
pdfinfo ../fig1_v19.pdf | grep -E "Page size"
python3 -c "from PIL import Image; im=Image.open('../fig1_v19.png'); im.save('../fig1_v19.png', dpi=(600, 600)); print('png', im.size)"

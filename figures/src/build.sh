#!/bin/bash
# Builds the figures, each as a PDF file of its own: figures/src/<name>.tex -> figures/<name>.pdf
#     bash figures/src/build.sh                 all figures
#     bash figures/src/build.sh idea            only this one
# idea.tex and architecture.tex are drawn by hand, the others are written by tables/src/make_tables.py.
set -euo pipefail
cd "$(dirname "$0")"
names=("$@")
[ $# -eq 0 ] && names=(idea architecture tracking leadshare pressure studies cases casesparts casesextremes)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for name in "${names[@]}"; do
  if ! pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$name.tex" > "$tmp/$name.out"; then
    grep -A 4 '^!' "$tmp/$name.out" >&2
    exit 1
  fi
  cp "$tmp/$name.pdf" "../$name.pdf"
  echo "figures/$name.pdf"
done

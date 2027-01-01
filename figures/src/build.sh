#!/bin/bash
# Builds the figures, each as a PDF file of its own: figures/src/<name>.tex -> figures/<name>.pdf
#     bash figures/src/build.sh                 all figures
#     bash figures/src/build.sh idea            only this one
# idea.tex and architecture.tex are drawn by hand, the others are written by tables/src/make_tables.py.
set -euo pipefail
cd "$(dirname "$0")"
names=("$@")
[ $# -eq 0 ] && names=(idea architecture tracking leadshare pressure efficiency studies cases casesparts casesextremes $([ ! -f lookback.tex ] || echo lookback))
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export tmp
one() {
  if ! pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$1.tex" > "$tmp/$1.out"; then
    grep -A 4 '^!' "$tmp/$1.out" >&2
    exit 255                                                                # xargs stops
  fi
  cp "$tmp/$1.pdf" "../$1.pdf"
  echo "figures/$1.pdf"
}
export -f one
printf '%s\n' "${names[@]}" | xargs -P "$(nproc)" -I{} bash -c 'one {}'

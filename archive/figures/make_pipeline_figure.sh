#!/usr/bin/env bash
# Render the pipeline HTML to PDF (vector, for paper) and PNG (preview).
# Uses headless Chrome for fidelity to web fonts and CSS.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
HTML="$HERE/make_pipeline_figure.html"
OUT="$ROOT/paper/figures"
mkdir -p "$OUT"

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [[ ! -x "$CHROME" ]]; then
  echo "Chrome not found at $CHROME" >&2
  exit 1
fi

# Vector PDF — page size comes from CSS @page rule in the HTML.
"$CHROME" \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --no-pdf-header-footer \
  --print-to-pdf="$OUT/pipeline.pdf" \
  "file://$HTML" \
  > /dev/null 2>&1

# Retina PNG (1400x440 @ 2x = 2800x880).
"$CHROME" \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --hide-scrollbars \
  --window-size=1500,460 \
  --force-device-scale-factor=2 \
  --screenshot="$OUT/pipeline.png" \
  "file://$HTML" \
  > /dev/null 2>&1

echo "wrote $OUT/pipeline.pdf"
echo "wrote $OUT/pipeline.png"

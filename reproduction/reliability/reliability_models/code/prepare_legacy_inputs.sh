#!/usr/bin/env bash
# Stage local copies for archived scripts that expect code/data and code/results.
set -e
CODE="$(cd "$(dirname "$0")" && pwd)"
SRC="$CODE/../inputs"

mkdir -p "$CODE/data" "$CODE/results/intermediate" \
         "$CODE/results/hpo/ml_model_families_hpo100_reliability_evaluation/cv_cache"

cp -Rn "$SRC/data/." "$CODE/data/"
cp -n "$SRC/intermediate/"*.csv "$CODE/results/intermediate/"
cp -Rn "$SRC/cv_cache/." "$CODE/results/hpo/ml_model_families_hpo100_reliability_evaluation/cv_cache/"

echo "Data, feature tables, and CV cache are ready."
echo "  $CODE/data"
echo "  $CODE/results/intermediate"
echo "  $CODE/results/hpo/ml_model_families_hpo100_reliability_evaluation/cv_cache"
echo
echo "Legacy input copies are ready under $CODE."

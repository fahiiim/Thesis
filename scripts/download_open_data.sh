#!/usr/bin/env bash
# Download the openly licensed datasets into data/raw/<name>/ (resumable; re-run after interruptions).
#   bash scripts/download_open_data.sh            # HAM10000 + ISIC 2018 masks + ISIC 2019   (~13 GB)
#   bash scripts/download_open_data.sh --isic2020 # also ISIC 2020 training JPEGs           (+~24 GB)
# Licences: HAM10000 CC BY-NC 4.0; ISIC challenge data CC BY-NC / CC-0. Cite the sources in the paper.
# Datasets behind registration forms (PH2, Derm7pt, DDI, PAD-UFES-20, BCN20000) are listed at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
S3=https://isic-challenge-data.s3.amazonaws.com

fetch() {  # fetch <url> <dir> [filename]
  local url=$1 dir=$2 file
  file="$dir/${3:-$(basename "${url%%\?*}")}"
  mkdir -p "$dir"
  if [ -f "$file.ok" ]; then echo "have $file"; return; fi
  echo "downloading $url"
  curl -fL --retry 5 -C - -o "$file" "$url"
  case "$file" in *.zip) unzip -q -n "$file" -d "$dir" ;; esac
  touch "$file.ok"
}

# HAM10000 (Harvard Dataverse doi:10.7910/DVN/DBW86T): metadata, images, Tschandl lesion masks.
fetch "https://dataverse.harvard.edu/api/access/dataset/:persistentId/?persistentId=doi:10.7910/DVN/DBW86T" \
  "$RAW/ham10000" dataverse_bundle.zip || {
  echo "Bulk Dataverse download failed. Download the files manually from https://doi.org/10.7910/DVN/DBW86T into $RAW/ham10000/"; }
# The bundle contains inner zips (image parts, segmentations); unpack them in place.
find "$RAW/ham10000" -name "*.zip" ! -name "dataverse_bundle.zip" -exec unzip -q -n {} -d "$RAW/ham10000" \; 2>/dev/null || true

# ISIC 2018 Task 1 lesion masks and Task 2 attribute masks (images are HAM10000 images).
fetch "$S3/2018/ISIC2018_Task1_Training_GroundTruth.zip" "$RAW/isic2018"
fetch "$S3/2018/ISIC2018_Task2_Training_GroundTruth_v3.zip" "$RAW/isic2018"

# ISIC 2019 training set (HAM10000 + BCN_20000 + MSK).
fetch "$S3/2019/ISIC_2019_Training_Input.zip" "$RAW/isic2019"
fetch "$S3/2019/ISIC_2019_Training_GroundTruth.csv" "$RAW/isic2019"
fetch "$S3/2019/ISIC_2019_Training_Metadata.csv" "$RAW/isic2019"

if [ "${1:-}" = "--isic2020" ]; then
  fetch "$S3/2020/ISIC_2020_Training_JPEG.zip" "$RAW/isic2020"
  fetch "$S3/2020/ISIC_2020_Training_GroundTruth_v2.csv" "$RAW/isic2020"
  fetch "$S3/2020/ISIC_2020_Training_Duplicates.csv" "$RAW/isic2020"
fi

cat <<'TXT'

Done with the open datasets. Request access and place these manually (needed by Phase 5):
  data/raw/ph2/         https://www.fc.up.pt/addi/ph2%20database.html            (form)
  data/raw/derm7pt/     https://derm.cs.sfu.ca                                    (registration; keep meta/ and images/)
  data/raw/ddi/         https://ddi-dataset.github.io                             (Stanford AIMI agreement)
  data/raw/pad_ufes20/  https://data.mendeley.com/datasets/zr7vgbcyr2/1          (open; zip with metadata.csv)
  data/raw/bcn20000/    https://api.isic-archive.com/collections/249/             (BCN20000 collection + metadata CSV)
Then run: python -m scripts.phase run phase0
TXT

#!/usr/bin/env bash
# Download the openly licensed datasets into data/raw/<name>/ (resumable; re-run after interruptions).
#   bash scripts/download_open_data.sh            # HAM10000 metadata/masks + ISIC 2018 masks + ISIC 2019 (~9.9 GB)
#   bash scripts/download_open_data.sh --isic2020 # also ISIC 2020 training JPEGs           (+~24 GB)
# Licences: HAM10000 CC BY-NC 4.0; ISIC challenge data CC BY-NC / CC-0. Cite the sources in the paper.
# Datasets behind registration forms (PH2, Derm7pt, DDI, PAD-UFES-20, BCN20000) are listed at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
ISIC=https://isic-archive.s3.amazonaws.com/challenges   # moved from isic-challenge-data in 2025
DV=https://dataverse.harvard.edu/api/access/datafile     # HAM10000, doi:10.7910/DVN/DBW86T

fetch() {  # fetch <url> <dir> [filename]: resumable download, then unzip; marks success with <file>.ok
  local url=$1 dir=$2 file
  file="$dir/${3:-$(basename "${url%%\?*}")}"
  mkdir -p "$dir"
  if [ -f "$file.ok" ]; then echo "have $file"; return; fi
  echo "[$(date +%T)] downloading $file"
  # Many ranged connections: these S3 hosts throttle each connection (~12 KB/s from some networks).
  python3 scripts/fetch_parallel.py "$url" "$file" --connections "${CONNECTIONS:-64}" --chunk-mb 2
  case "$file" in *.zip) unzip -q -n "$file" -d "$dir" && rm -f "$file" ;; esac
  touch "$file.ok"
  echo "[$(date +%T)] done $file"
}

# HAM10000: metadata (original CSV), two image parts, Tschandl lesion masks.
fetch "$DV/4338392?format=original" "$RAW/ham10000" HAM10000_metadata.csv
fetch "$DV/3838943" "$RAW/ham10000" HAM10000_segmentations_lesion_tschandl.zip
# The 10,015 HAM10000 images are also inside the ISIC 2019 archive (same ISIC ids), which the parser uses
# when these archives are absent. Pass --ham-archives to download them anyway (+2.8 GB).
if [[ " $* " == *" --ham-archives "* ]]; then
  fetch "$DV/3172585" "$RAW/ham10000" HAM10000_images_part_1.zip
  fetch "$DV/3172584" "$RAW/ham10000" HAM10000_images_part_2.zip
fi

# ISIC 2018 Task 1 lesion masks and Task 2 attribute masks. They belong to ISIC archive images
# ISIC_0000000-ISIC_0016072, 2,593 of which are in ISIC 2019 (not HAM10000), so they attach once ISIC 2019 is registered.
fetch "$ISIC/2018/ISIC2018_Task1_Training_GroundTruth.zip" "$RAW/isic2018"
fetch "$ISIC/2018/ISIC2018_Task2_Training_GroundTruth_v3.zip" "$RAW/isic2018"

# ISIC 2019 training set (HAM10000 + BCN_20000 + MSK).
fetch "$ISIC/2019/ISIC_2019_Training_GroundTruth.csv" "$RAW/isic2019"
fetch "$ISIC/2019/ISIC_2019_Training_Metadata.csv" "$RAW/isic2019"
fetch "$ISIC/2019/ISIC_2019_Training_Input.zip" "$RAW/isic2019"

if [[ " $* " == *" --isic2020 "* ]]; then
  fetch "$ISIC/2020/ISIC_2020_Training_JPEG.zip" "$RAW/isic2020"
  fetch "$ISIC/2020/ISIC_2020_Training_GroundTruth_v2.csv" "$RAW/isic2020"
  fetch "$ISIC/2020/ISIC_2020_Training_Duplicates.csv" "$RAW/isic2020"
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

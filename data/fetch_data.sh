#!/usr/bin/env bash
# Download the three public corpora at the exact versions used in the paper
# and verify them against data/SHA256SUMS.txt.
# The raw corpora are NOT redistributed in this repository; please cite the
# original authors (see README.md, "Data").
set -euo pipefail
cd "$(dirname "$0")"
RAW=raw
mkdir -p "$RAW"
cd "$RAW"

# 1) DEPHIDES small_dataset (github.com/ebubekirbbr/dephides), commit e66ef86f (2024-07-30)
if [ ! -f dephides_small_dataset/train.txt ]; then
  git clone --quiet https://github.com/ebubekirbbr/dephides.git _dephides
  git -C _dephides checkout --quiet e66ef86fc93c6881c194833d479db9862354d7c4
  mkdir -p dephides_small_dataset
  cp _dephides/dataset/small_dataset/{train,val,test,meta}.txt dephides_small_dataset/
  rm -rf _dephides
fi

# 2) PDD, Sahingoz et al. 2019 (github.com/ebubekirbbr/pdd), commit 90b394d8 (2019-05-30)
if [ ! -f pdd/data_phishing_37175.json ]; then
  git clone --quiet https://github.com/ebubekirbbr/pdd.git _pdd
  git -C _pdd checkout --quiet 90b394d8f9fb5d5dc48400e8bf46b001ce42999f
  mkdir -p pdd
  cp _pdd/input/data_legitimate_36400.json _pdd/input/data_phishing_37175.json pdd/
  rm -rf _pdd
fi

# 3) PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository, id 967, CC BY 4.0).
#    The official CSV uses CRLF line endings; the file used in the paper is the same
#    file with LF line endings (identical content, SHA-256 in SHA256SUMS.txt).
if [ ! -f phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv ]; then
  mkdir -p phiusiil
  # If the UCI server is unreachable, put the official archive at data/raw/phiusiil/uci.zip yourself.
  [ -f phiusiil/uci.zip ] || curl -fL -o phiusiil/uci.zip "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
  python3 - <<'PY'
import zipfile, pathlib
z = zipfile.ZipFile("phiusiil/uci.zip")
name = [n for n in z.namelist() if n.endswith(".csv")][0]
data = z.read(name).replace(b"\r\n", b"\n")
pathlib.Path("phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv").write_bytes(data)
PY
  rm phiusiil/uci.zip
fi

# Verify
if command -v sha256sum >/dev/null; then sha256sum -c ../SHA256SUMS.txt
else shasum -a 256 -c ../SHA256SUMS.txt; fi
echo "All corpora downloaded and verified in data/raw/"

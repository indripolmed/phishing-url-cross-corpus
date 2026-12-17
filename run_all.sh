#!/usr/bin/env bash
# Full pipeline of the paper, from download to summary tables (about 4-5 h on 2 cores).
set -euo pipefail
cd "$(dirname "$0")"
bash data/fetch_data.sh
mkdir -p work
python src/preprocess/build_corpus.py data/raw/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv \
       data/raw/dephides_small_dataset data/raw/pdd work/corpus.pkl
python wp3/verify_splits.py
for T in PDD PHI DEP; do python wp3/run_wp3.py "$T" 0,1,2,3,4 wp3/out; done
python wp3/analyze_wp3.py wp3/out
python wp3/boot_wp3.py wp3/out 1000
python wp3/ablate/run_ablate.py
python wp3/ablate/analyze_ablate.py
python wp3/ablate/char_ablate.py
python wp3/wp6_run.py
python wp3/wp6_analyze.py
python wp3/rest_run.py
python wp3/grouping_label.py
python summarize.py --check

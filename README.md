# Construction artifacts and cross-corpus failure of lexical phishing URL classifiers

Code, data splits and result tables for the article

> A. R. Lubis, I. Sulistianingsih and D. Sanjaya, "Construction Artifacts and Cross-Corpus Failure of Lexical Phishing URL Classifiers: A Leakage-Aware Re-Evaluation on Three Public Corpora," submitted to *IEEE Access* (manuscript Access-2026-68302, a resubmission of Access-2026-57591).

The repository reproduces every number in the revised manuscript from the three public corpora, which are downloaded at pinned versions and checked against SHA-256 checksums. The raw corpora are not redistributed here.

## Contents

```
data/
  fetch_data.sh             downloads PhiUSIIL, DEPHIDES and PDD at the versions used, verifies checksums
  SHA256SUMS.txt
src/preprocess/
  build_corpus.py           harmonized corpus: normalization, de-duplication, conflicting labels,
                            DEPHIDES subsample (150,000), registered domains, RAW/NORM/HOST features
wp3/
  lib_final.py              feature views, model grids, grouped tuning, thresholds, metrics
  splits_domain_5seed.csv.xz  EVAL / CAL / REF split of each target's external pool (5 seeds), as used in the paper
  split_sizes.csv           size, class counts and number of registered domains of every part
  verify_splits.py          checks the rebuilt corpus and the splits against the paper
  run_wp3.py                source models and in-domain reference (LR, RF, LightGBM; RAW, NORM, HOST)
  analyze_wp3.py            four threshold procedures, calibration-budget curves, Platt / isotonic calibration
  boot_wp3.py               paired cluster bootstrap over registered domains (B = 1000)
  ablate/run_ablate.py      cue ablation: RAW, NOCUE (19 lexical features), CUEONLY (6 structural cues)
  ablate/analyze_ablate.py  ablation scores and matched-sample analysis (HTTPS x path x length quintile)
  ablate/char_ablate.py     character n-gram ablation: FULL, NORM, PATHQ, HOST strings
  wp6_run.py                extra baselines (NB, DT, linear SVM, XGBoost, char n-gram LR),
                            tuning budget K = 2 / 32, ungrouped inner validation
  wp6_analyze.py            baseline scores and prevalence re-weighting (1-50 %)
  rest_run.py               encoded-URL subsets, alternative groupings, source-corpus identification, K = 64
  grouping_label.py         coarser grouping by domain label without suffix
summarize.py                rebuilds every summary table from the per-seed rows; --check compares with results/
figures/make_figures.py     draws the design, decomposition, calibration-budget and reliability figures
results/                    reference outputs from the runs reported in the paper, including
                            wp3/selected_hyperparameters.csv (configuration chosen for each of the 819 fitted models)
run_all.sh                  the whole pipeline in order
```

## Environment

Python 3.10 with the versions in `requirements.txt` (the runs in the paper used exactly these):

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`tldextract` is used with its bundled Public Suffix List snapshot (`suffix_list_urls=()`), so registered domains do not depend on network access; keep version 5.4.0 to obtain the same domains.

## Data

| Corpus | Source used | Version | License / terms |
|---|---|---|---|
| PhiUSIIL | UCI Machine Learning Repository, dataset 967 | official CSV, converted from CRLF to LF line endings | CC BY 4.0 |
| DEPHIDES (`small_dataset`) | github.com/ebubekirbbr/dephides | commit e66ef86f (2024-07-30) | see the source repository |
| PDD (Sahingoz et al., 2019) | github.com/ebubekirbbr/pdd | commit 90b394d8 (2019-05-30) | see the source repository |

```
bash data/fetch_data.sh        # writes data/raw/ and verifies data/SHA256SUMS.txt
```

If the UCI server is unreachable, place the official archive `phiusiil+phishing+url+dataset.zip` in `data/raw/phiusiil/` as `uci.zip` and run the script again; the checksum confirms the file.

## Reproducing the paper

Run everything from the repository root (`bash run_all.sh`), or step by step:

```
# 1. Harmonized corpus (about 1 minute)
mkdir -p work
python src/preprocess/build_corpus.py data/raw/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv \
       data/raw/dephides_small_dataset data/raw/pdd work/corpus.pkl
python wp3/verify_splits.py            # must print "OK" twice

# 2. Main experiment (Sections V-A to V-D)
for T in PDD PHI DEP; do python wp3/run_wp3.py $T 0,1,2,3,4 wp3/out; done
python wp3/analyze_wp3.py wp3/out
python wp3/boot_wp3.py wp3/out 1000

# 3. Construction-artifact ablations (Section V-E)
python wp3/ablate/run_ablate.py
python wp3/ablate/analyze_ablate.py
python wp3/ablate/char_ablate.py

# 4. Baselines, tuning budget, grouping and prevalence (Sections V-F to V-H)
python wp3/wp6_run.py
python wp3/wp6_analyze.py
python wp3/rest_run.py
python wp3/grouping_label.py

# 5. Summary tables and figures
python summarize.py --check
python figures/make_figures.py
```

`build_corpus.py` reproduces the corpus row for row; `verify_splits.py` checks this with a SHA-256 fingerprint before any model is trained, because the split file indexes rows of that corpus. The training scripts (`run_wp3.py`, `boot_wp3.py`, `ablate/run_ablate.py`, `wp6_run.py`) skip seeds whose output file already exists, so an interrupted run can be resumed.

The full pipeline took about 4–5 hours on a 2-core machine with 4 GB of memory (main experiment about 1.5 h of model fitting; the K = 64 tuning-budget runs about 1 h).

`summarize.py --check` compares the rebuilt summaries with `results/`. On the original runs it reports `OK` for all ten tables (exact equality; the bootstrap table within 1e-6 because bootstrap draws are stored as float32). Model training uses fixed seeds; with the package versions above, results should match to the reported precision, but tree libraries can differ in the last digits across CPU architectures.

## Where each result comes from

| Manuscript | File (in `results/`, or regenerated in `wp3/`) |
|---|---|
| Table II (corpora, duplicates, overlap) | output of `build_corpus.py`; `wp3/split_sizes.csv` |
| Main results, threshold procedures, Δ_thr, Δ_res with 95% CIs | `wp3/agg_macro_f1.csv`, `wp3/decomposition_per_seed.csv`, `wp3/bootstrap_ci_cluster.csv` |
| Calibration-budget curve | `wp3/summary_learning_curve_RAW_LightGBM.csv` (rows in `wp3/rows_curve.csv`) |
| Probability calibration (Brier, NLL, ECE, slope, intercept) | `wp3/summary_calibration_RAW_LightGBM.csv` (rows in `wp3/rows_calib.csv`; reference copy gzipped) |
| Cue ablation and matched samples | `ablate/summary_ablate_LightGBM.csv` |
| Character n-gram ablation | `ablate/summary_char_ablate.csv` |
| Extra baselines | `wp6/summary_baselines.csv` |
| Tuning budget K = 2 / 8 / 32 and ungrouped validation | `wp6/summary_sensitivity.csv`; K = 64 in `rest/k64_rows.csv` |
| Prevalence | `wp6/summary_prevalence.csv` |
| Encoded URLs | `rest/obfuscation_rates.csv`, `rest/obfuscation_subset_rows.csv` |
| Alternative groupings | `rest/grouping_alt_rows.csv`, `rest/grouping_label_rows.csv` |
| Source-corpus identification | `rest/source_id_rows.csv`, `rest/source_id_confusion_rep0.json` |
| Selected hyperparameters, inner-CV scores, source thresholds | `wp3/selected_hyperparameters.csv` |
| Figures (design, decomposition, calibration budget, reliability) | `figures/make_figures.py` |

Abbreviations: PHI = PhiUSIIL, DEP = DEPHIDES, PDD = Sahingoz et al. corpus; `train = REF` is the in-domain reference trained on the target's REF part. Thresholds: `t0.5` default, `t_source` optimal on source out-of-fold predictions, `t_cal1pct` chosen on 1% labelled target URLs from CAL (20 draws), `t_oracle` optimal on EVAL.

## Notes

- The EVAL / CAL / REF assignment was generated once and is distributed as `wp3/splits_domain_5seed.csv.xz`; `verify_splits.py` checks its defining properties (domain-disjoint parts, no registered domain shared with the other two corpora, recorded sizes).
- Per-URL predicted probabilities on EVAL and CAL are written by `run_wp3.py` to `wp3/out/wp3_<target>_seed<s>.npz` (about 100 MB in total) and are not stored in the repository.
- The reliability figure reads the binned values used in the paper from `figures/reliability_bins.csv`; `python figures/make_figures.py --bins` recomputes them from the seed-0 predictions with a fixed draw of 1,000 CAL URLs, which gives a close but not identical curve because the CAL draw differs.
- Some comments and docstrings in the experiment scripts are in Indonesian.
- No temporal evaluation is included: none of the three corpora records collection dates.

## License

Code: MIT (see `LICENSE`). The corpora remain under their original terms; please cite their authors when using them.

## Citation

See `CITATION.cff`.

# Business Entity Resolution — Pipeline

ML Challenge 2026. Matches noisy business records across 3 sources: for every
Source-1 (S1) entity, find all matching Source-2 / Source-3 records. Scored by
macro-averaged **F_0.5** (precision-weighted), singletons included.

## Approach

Two stages, run **per country** (matches always share a country — verified in EDA,
so country is a hard blocking partition; the test country `France` is discovered
from the data, never hard-coded):

1. **Blocking / candidate generation** (`blocking.py`) — a CSR inverted index over
   discriminative keys, queried with NumPy:
   - `n:<tok>` name content tokens (legal suffixes removed)
   - `ns:<sorted>` sorted name tokens (exact / reordered names)
   - `a:<tok>` address tokens (abbreviation- and state-normalized)
   - `h:<num>|<locality>` **composite house-number × locality** keys — the key that
     rescues cross-script and heavily-abbreviated India matches, where the bare
     house number is too common city-wide and the locality token alone is dropped.
   Keys with document frequency > `MAX_BUCKET` are dropped as non-discriminative;
   each kept key is IDF-weighted and a query keeps the top-N candidates.
   Measured blocking recall ceiling ≈ **94.5%** (train, both countries).

2. **Matching model** (`features.py` + `fit.py`) — a `HistGradientBoostingClassifier`
   over 29 string-similarity / structural features per candidate pair (token &
   char-n-gram Jaccard, rapidfuzz WRatio/token-sort/token-set/partial, Jaro-Winkler,
   house-number overlap, length ratios, and native-script / domain / empty-address
   flags). Trained on blocking candidates labeled from ground truth (positives =
   true matches found in candidates; hard negatives = other candidates), with
   per-entity negative sampling. Singletons are included so the model learns to
   reject all their candidates → empty prediction (worth 1.0 under macro F_0.5).
   The decision threshold is tuned on a held-out S1 slice to maximize macro F_0.5.

Text normalization (`normalize.py`): NFKD + `unidecode` (Indic→Latin, accent
stripping), lowercasing, punctuation→space, address abbreviation + US/India state
canonicalization, leading-zero stripping on house numbers.

## Layout

```
dataset/          competition data (not committed): train/, test/
output/           generated submission TSVs (not committed)
work/             caches + trained model (not committed)
docs/DOCUMENTATION.md  solution write-up
src/
  config.py       paths + knobs
  normalize.py    text normalization
  data.py         TSV loading, normalization caching, train/val split
  blocking.py     CSR inverted index + candidate query
  features.py     per-pair feature vector (23 features)
  pipeline.py     per-country views, candidate generation, feature batches
  metrics.py      macro/micro F_0.5
  fit.py          train model + tune threshold on held-out split -> work/model.pkl
  predict.py      run test set (single process) -> output/ TSVs
  predict_par.py  run test set (process-parallel) -> output/ TSVs
  run_pipeline.py orchestrator (fit -> predict)
```

## Run

Place the competition data under `dataset/train/` and `dataset/test/` at the repo root.

```bash
pip install -r requirements.txt
cd src   # modules import each other flat; run from src/

# 1) train + tune threshold (writes work/model.pkl, work/threshold.txt)
python -u fit.py --sample-per-country 150000 --max-val-per-country 30000 --topn 120

# 2) predict the full test set (writes output/matching_results.tsv + candidate_pairs.tsv)
#    predict_par.py parallelizes scoring across processes (recommended, ~4x faster);
#    predict.py is the single-process equivalent.
python -u predict_par.py --workers 5
```

First run normalizes and caches the sources under `work/*.pkl` (~11 min); later
runs reuse the cache. Validate the submission before uploading:

```bash
python utils/validate_submission.py   # from the competition starter kit \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir dataset/test
```

## Notes / constraints honored
- Final model is scikit-learn `HistGradientBoostingClassifier` (BSD-3, well under
  8B parameters). No external data lookups — only the provided train/test data.
- Every test S1 entity gets exactly one row; matches are a subset of candidates;
  IDs are S2/S3 only.
- Machine used: 16.8 GB RAM, 8 CPU, no GPU. Per-country index building frees each
  country's view before the next to bound peak memory.

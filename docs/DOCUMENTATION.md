# ML Challenge 2026: Business Entity Resolution Solution

## 1. Executive Summary

We solve the cross-source business entity resolution task with a classic **blocking + gradient-boosted pair classifier** pipeline, engineered for the specific noise patterns found in our EDA. Our two core innovations are (1) **composite house-number × locality blocking keys** (`h:<number>|<locality>`), which lift the blocking recall ceiling from 82.9% to 94.5% by rescuing cross-script and heavily-abbreviated matches that share no name tokens, and (2) **script/quality flag features** that let the classifier learn a separate decision boundary for cross-script pairs (S1 Latin vs. S2/S3 native Indic), where name-similarity evidence is systematically degraded. The final matcher is a scikit-learn `HistGradientBoostingClassifier` over 23 string-similarity and flag features, with the decision threshold tuned to maximize **macro F_0.5** — the exact leaderboard metric — on a deterministic held-out split.

---

## 2. Methodology

### 2.1 Problem Analysis (EDA insights)

Key findings from exploratory analysis of the training data (2.21M S1 / 5.03M S2 / 5.29M S3 records, US + India):

- **Country is a perfect hard partition.** 100% of ground-truth matched pairs share the same `country` label. All blocking and matching therefore happens within country — a free ~3× reduction in comparison space. The pipeline discovers countries from the data (never hard-codes `{US, India}`), so France in the test set flows through automatically.
- **Matching is dense, not sparse.** A matched S1 entity has on average 3.46 matches in S2/S3; only ~5.6% of S1 entities are true singletons. Recall cannot be ignored, but under F_0.5 a false merge on any entity (especially a singleton, which flips 1.0 → 0.0) costs twice a missed match.
- **Cross-script matches are real and one-sided.** S1 names are entirely Latin script, but ~6.6% of matched S2/S3 names are in native scripts (Devanagari and others). Machine transliteration of vowels diverges, so *name* comparison frequently fails on these pairs — however, their *addresses* remain Latin on both sides, so address evidence must carry the match.
- **Addresses are the most reliable signal.** House number + locality tokens survive abbreviation noise (`Rd`/`Road`), transliteration variance, and reordering far better than business names, which vary by legal suffix, DBA/trade name, and word order.
- **Noise patterns confirmed from the spec and samples:** legal-suffix inconsistency (Pvt/Private/Ltd/Limited), `&` vs `and`, token transpositions, missing PIN/state components, landmark references, and municipal numbering formats (leading zeros).

### 2.2 Solution Strategy

**Approach Type:** Blocking + Classifier (per-country inverted-index blocking → feature extraction → gradient-boosted trees → F_0.5-tuned threshold)

**Core Innovation:** composite `house-number|locality` blocking keys plus script-aware flag features — together they address the hardest subpopulation (cross-script Indian records) at both the recall stage (blocking) and the precision stage (classifier).

Pipeline stages:

```
TSV sources ──▶ normalize (unicode→Latin, canonicalize, flags) ──▶ cache
per country:  view (S1 | S2+S3 pool) ──▶ CSR inverted index ──▶ top-100 candidates/S1
              candidates ──▶ 23-dim feature vector/pair ──▶ HistGradientBoosting
              proba ≥ tuned threshold ──▶ matching_results.tsv
              candidates              ──▶ candidate_pairs.tsv
```

---

## 3. Candidate Generation (Blocking)

Naive comparison is ~1.7M S1 × ~10M pool = 10¹³ pairs. Blocking reduces this to ≈100 candidates per S1 (~170M pairs total, a ~1000× reduction) while preserving a 94.5% recall ceiling.

**Structure.** One inverted index per country over the S2+S3 pool, stored in CSR format (key → sorted postings list). Keys with document frequency above **MAX_BUCKET = 400** are dropped at build time — they are non-discriminative (e.g. `road`, `nagar`, `bank`) and would otherwise dominate both candidate lists and query cost. In the India training pool this drops 16,860 of 7.44M keys.

**Blocking keys used** (emitted per record after normalization):

| Key | Definition | Rationale |
|---|---|---|
| `n:<token>` | each name content token (≥3 chars; legal-suffix/stopword noise removed) | catches name-token overlap; dropping `pvt`/`ltd`/`corp` avoids mega-buckets that carry no signal |
| `ns:<sorted name tokens>` | whole sorted name-token set as one key | exact/near-exact names share one very strong key; robust to word-order transposition |
| `a:<token>` | each address token ≥3 chars | address-token overlap; the most reliable field |
| `h:<house_number>|<locality_token>` | composite of normalized house number (leading zeros stripped) with up to 12 alphabetic locality tokens | **the critical key.** `12 mg road` vs `12 एमजी रोड` share nothing at name level and their bare house-number key is bucket-capped — but the composite `h:12|mg` requires number AND locality to agree, making it both discriminative and noise-robust |

**Query.** For each S1: select its top-30 keys by IDF (rarest keys first), concatenate their postings, score each pool record by the summed IDF of shared keys, and keep the **top 100** via `argpartition`. IDF weighting ensures sharing `h:12|mg` counts far more than sharing `a:street`.

**How we ensured true matches were not lost:**

- We measured the **recall ceiling** directly: the fraction of ground-truth matched pairs that appear anywhere in the index's shared-key space (top-N = ∞). Initial key design: **82.9%**. Error analysis showed the losses concentrated in cross-script Indian pairs whose only stable commonality is house number + locality. Adding the composite `h:` keys raised the ceiling to **94.5%** in both countries.
- We then measured **recall@top-N** on the ceiling: 90.2% (India) / 92.3% (US) at N=100 — within ~2-4 points of the ceiling, so N=100 captures nearly everything blocking can see, while N=50 measurably loses true matches and N>100 costs linear compute for ~1 point.
- Country partitioning is provably lossless (100% of GT matches share country).
- Every matched ID in `matching_results.tsv` is by construction a subset of that entity's row in `candidate_pairs.tsv`.

**Candidate pairs generated (full test set):** 157,797,666 across 1,732,544 S1 entities (avg 91.2 per entity; France 23,057,210 over 259,452 S1 / pool 1,434,993 — India 78,021,422 over 809,986 / 4,717,565 — US 56,719,034 over 663,106 / 3,817,031). 1,749 entities received zero candidates and are predicted empty.

---

## 4. Matching Model

**Model type:** scikit-learn `HistGradientBoostingClassifier` (BSD-3 licensed, satisfies the MIT/Apache-2.0 permissive-license rule; ~tens of millions of parameters at most, far below the 8B limit). Hyperparameters: `max_iter=500, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=1.0`, early stopping on a 10% internal fraction (`n_iter_no_change=30`).

Trees over hand-engineered similarity features beat neural matchers here on both engineering time and inference cost (89μs/pair after optimization), and they naturally exploit the flag-feature interactions described below.

**Features used (23 per pair):**

- **Name features:** token Jaccard, token cosine, *content-token* Jaccard (noise words removed), rapidfuzz `WRatio`, `token_set_ratio`, Jaro-Winkler, name length ratio.
- **Address features:** token Jaccard, token cosine, `WRatio`, `token_set_ratio`, Jaro-Winkler, address length ratio, **house-number overlap fraction** (normalized numbers).
- **Cross-field:** combined name+address token Jaccard, name×address product, best-of-all-similarities.
- **Flags / quality:** name-in-native-script, address-in-native-script, name-looks-like-domain/handle, address-empty (each side), both-addresses-present.

The Jaccard/cosine family captures token overlap; edit-based metrics (JW, WRatio) capture typos and abbreviations that overlap misses; `token_set` handles subset relations (`IBM` ⊂ `IBM India Pvt Ltd`); house-number overlap is a high-precision address signal. The script flags let the model *discount name evidence on cross-script pairs* instead of us hand-writing rules — learned, not hardcoded.

**Feature normalization pipeline** (applied once per record, cached to disk): NFKD + `unidecode` → lowercase → non-alphanumeric to spaces; address abbreviation canonicalization (`rd→road`, `st→street`, …); US/Indian state canonical maps; leading-zero strip on house numbers.

**Training data construction:**

- Deterministic held-out validation split by entity-id modulo (`id % 100 < 5`) — reproducible, no leakage.
- **Positives:** ground-truth matches ∩ blocking candidates (training only on pairs blocking can actually produce).
- **Hard negatives:** sampled from each entity's *non-matching candidates* at ~3:1 negative:positive — not random pool records, which are trivially separable and teach nothing. The model must split plausible-looking non-matches, exactly what it faces at inference.
- Training size: 100k sampled S1 entities per country → **2,523,556 pairs** (632,169 positives, 25.1% positive rate; India 311,905 pos / 951,033 neg, US 320,264 pos / 940,354 neg). Model trained in 276s (all 500 boosting iterations used).

**Threshold selection method:** sweep 15 thresholds (0.3 → 0.995) on the validation split, computing **macro F_0.5 per S1 entity including singletons** (empty-vs-empty = 1.0, exactly the leaderboard rule); pick the argmax. Precision-heavy F_0.5 pushes the optimum high (≈0.95–0.99): on borderline evidence, predicting "no match" is the better bet.

**Inference engineering:** full-test scoring (~170M pairs × 89μs ≈ 4.3 h single-thread) is parallelized with `ProcessPoolExecutor` (threads are useless under the GIL — measured 0.87–0.92×). The parent generates candidates per country (index stays in one process), dumps the country view + candidate arrays to disk, then a fresh worker pool per country loads them once in its initializer and scores S1 shards of 2000, writing shard TSVs that the parent concatenates. Peak memory stays under ~7 GB by freeing the previous country's view/index/sources before the next phase.

---

## 5. Results & Error Analysis

- **F_0.5 Score (macro, validation):** **0.9128** on 40,000 held-out entities (20k India + 20k US, 3,589,417 validation candidate pairs)
- **Best threshold:** **0.93** (micro precision 0.973 / micro recall 0.834 at that point)
- **Blocking recall ceiling:** 94.5% (both countries); recall@100: 90.2% India / 92.3% US.
- **Full test prediction:** 1,732,544 rows; 93.2% of entities matched ≥1 record; 5,538,457 matched IDs total (avg 3.43 per matched entity — consistent with the 3.46 train distribution).

**Common false positives (wrong merges):**
- Same-chain/same-brand different-location entities whose name tokens and even locality overlap (e.g. two branches of one bank or franchise in one city) — mitigated by house-number overlap and address-Jaccard features, but not eliminated.
- Pairs sharing a discriminative rare token in *different fields* (a name token that matches an address token), which IDF-weighted blocking surfaces and the classifier must veto via low combined-field features.

**Common false negatives (missed matches):**
- The ~5.5% of true matches lost above the blocking ceiling: pairs with empty or landmark-only addresses *and* heavily divergent names (no shared key survives).
- Cross-script pairs where even the address is native-script or empty — no Latin anchor exists on either field.
- Very short generic names (`A-1 Enterprises`) where bucket capping removes the only shared keys.

**Lessons / error-analysis driven fixes:** the composite `h:` key came directly from inspecting ceiling-lost pairs; the script flags came from observing that name-Jaccard distributions are bimodal by script; redundant rapidfuzz metrics (token_sort, partial — subsumed by WRatio) and char-n-gram Jaccards were cut after profiling showed they consumed ~60% of feature time for negligible signal.

---

## 6. Conclusion

A country-partitioned IDF-weighted inverted index with composite house-number×locality keys yields a 94.5% recall ceiling at ~1000× pair reduction; a 23-feature HistGradientBoosting classifier with hard-negative training and a macro-F_0.5-tuned high threshold converts that candidate set into a precision-heavy final matching. The biggest wins came from letting EDA dictate design: cross-script pairs are rescued by address evidence at the blocking stage and by script flags at the classification stage, and every component (keys, features, threshold) was validated against the exact leaderboard metric on a leakage-free held-out split.

---

## Appendix

### A. Code Artefacts

All source ships under `code/business_entity_resolution/` (run instructions in its `README.md`, pinned deps in `requirements.txt`). Entry points, run from `src/`:

```
src/
  config.py       paths + knobs (topn=100, max_bucket=400, neg ratio, ...)
  normalize.py    unicode→Latin, canonicalization, house numbers, script flags
  data.py         TSV loading, normalization caching (work/*.pkl), deterministic val split
  blocking.py     CSR inverted index build + IDF-weighted top-N query
  features.py     23-dim pair feature vector (S1-side precompute for speed)
  pipeline.py     per-country views, candidate generation, feature batches
  metrics.py      macro/micro F_0.5 (leaderboard-exact, singletons included)
  fit.py          train + threshold sweep -> work/model.pkl, work/threshold.txt
  predict.py      single-process test inference (reference)
  predict_par.py  process-parallel test inference -> output/matching_results.tsv
                  + output/candidate_pairs.tsv
```

Reproduce end-to-end:

```bash
pip install -r requirements.txt
cd src
python -u fit.py --sample-per-country 100000 --max-val-per-country 20000 --topn 100
python -u predict_par.py --workers 5
# validate from student_resource/:
python utils/validate_submission.py --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

First run normalizes and caches sources under `work/` (~11 min); later runs reuse caches. No external data, APIs, or services are used anywhere — only the provided training data and permissive-license libraries (numpy, scipy, scikit-learn, pandas, rapidfuzz, Unidecode).

### B. Additional Results

- Index statistics (India train pool): 7.44M keys kept, 36.97M postings, 16,860 keys dropped by the 400-bucket cap.
- **Rejected blocking extensions (measured, negative result):** hard-rule typed keys — PIN/postal-code keys (`p:<5-6 digit>`), phone keys (`t:<last10>`), name-abbreviation canonicalization (`intl`↔`international`, `inds`↔`industries`, `ent`↔`enterprises`, …), and transliteration stem keys (trailing-vowel strip, `kirana`/`kiran`), plus a relaxed second-pass query for near-empty candidate sets — were evaluated on 3,000 GT entities per country. Ceiling was unchanged (94.52% India / 94.61% US, identical to baseline) while recall@100 slightly *decreased* (−0.47 pt India) from candidate-union inflation, so none were adopted. Conclusion: the remaining ~5.5% above-ceiling losses share no stable textual signal (empty/landmark-only addresses with fully divergent names); the shipped key design sits at the data's information ceiling.
- Feature throughput: 256.7μs → 89.2μs per pair after profiling-driven pruning and S1-side precomputation (2.9×); thread-based parallelism measured 0.87–0.92× (GIL-bound), motivating process parallelism.
- Threshold sweep (validation macro F_0.5, full fit):

| thr | macroF0.5 | microP | microR |
|---|---|---|---|
| 0.30 | 0.7985 | 0.777 | 0.908 |
| 0.50 | 0.8359 | 0.829 | 0.903 |
| 0.70 | 0.8708 | 0.884 | 0.891 |
| 0.85 | 0.9050 | 0.947 | 0.861 |
| 0.90 | 0.9114 | 0.964 | 0.847 |
| **0.93** | **0.9128** | **0.973** | **0.834** |
| 0.95 | 0.9124 | 0.979 | 0.823 |
| 0.97 | 0.9086 | 0.986 | 0.805 |
| 0.99 | 0.8856 | 0.994 | 0.751 |

The optimum is interior to the sweep — F_0.5 declines on both sides, confirming the precision-heavy trade-off is fully exploited at 0.93.

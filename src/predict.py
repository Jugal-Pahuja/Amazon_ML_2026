"""Run the trained pipeline over the full test set and write submission outputs.

Produces (per README):
  output/matching_results.tsv  - final matches (scored)
  output/candidate_pairs.tsv   - blocking candidates fed to the model
One row per Source-1 test entity across all countries (France included); country
is discovered from the data, never hard-coded. Final matches are a subset of
candidates by construction.
"""
import os, time, pickle, argparse
from collections import defaultdict
import numpy as np

import config
import data as D
import pipeline as P


def predict_country(view, idx, model, thr, topn, match_fh, cand_fh, chunk=20000, log=print):
    n_written = 0
    s1_ids = view.s1_id
    for start in range(0, len(s1_ids), chunk):
        chunk_ids = s1_ids[start:start + chunk]
        s1_pos_all = []; cand_pos_all = []; owner = []; cand_id_all = []
        cand_per_s1 = {}
        for eid in chunk_ids:
            p = view.s1_pos[eid]
            cand, _ = P.candidates_for_s1(idx, view, p, topn)
            cids = [view.pool_id[c] for c in cand]
            cand_per_s1[eid] = cids
            for cp, cid in zip(cand, cids):
                s1_pos_all.append(p); cand_pos_all.append(cp)
                owner.append(eid); cand_id_all.append(cid)
        if s1_pos_all:
            X = P.compute_features(view, s1_pos_all, cand_pos_all)
            proba = model.predict_proba(X)[:, 1]
        else:
            proba = np.empty(0)
        scores_by = defaultdict(list)
        for eid, cid, pr in zip(owner, cand_id_all, proba):
            scores_by[eid].append((cid, float(pr)))
        for eid in chunk_ids:
            matched = [cid for cid, pr in scores_by.get(eid, []) if pr >= thr]
            cands = cand_per_s1[eid]
            match_fh.write(f"{eid}\t{','.join(matched)}\n")
            cand_fh.write(f"{eid}\t{','.join(cands)}\n")
            n_written += 1
        log(f"  [{view.country}] {n_written:,}/{len(s1_ids):,} S1 written")
    return n_written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(config.WORK_DIR, "model.pkl"))
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--thr-file", default=os.path.join(config.WORK_DIR, "threshold.txt"))
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]; topn = bundle["topn"]; max_bucket = bundle["max_bucket"]

    thr = args.threshold
    if thr is None and os.path.exists(args.thr_file):
        with open(args.thr_file) as f:
            thr = float(f.readline().strip())
    if thr is None:
        thr = config.DEFAULT_THRESHOLD
    print(f"threshold={thr} topn={topn} max_bucket={max_bucket}")

    t0 = time.time()
    s1 = D.load_source(config.TEST_SOURCE1, os.path.join(config.WORK_DIR, "te_s1.pkl"))
    s2 = D.load_source(config.TEST_SOURCE2, os.path.join(config.WORK_DIR, "te_s2.pkl"))
    s3 = D.load_source(config.TEST_SOURCE3, os.path.join(config.WORK_DIR, "te_s3.pkl"))
    print(f"test data loaded {time.time()-t0:.1f}s: S1={len(s1):,} S2={len(s2):,} S3={len(s3):,}")

    countries = sorted(set(s1.ctry))
    print("countries:", countries)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    total = 0
    with open(config.MATCHING_OUT, "w", encoding="utf-8") as mf, \
         open(config.CANDIDATE_OUT, "w", encoding="utf-8") as cf:
        mf.write("source1_entity_id\tmatched_entity_ids\n")
        cf.write("source1_entity_id\tcandidate_entity_ids\n")
        for c in countries:
            tc = time.time()
            view = P.CountryView(c, s1, s2, s3)
            print(f"[{c}] {view}")
            idx = P.build_index(view, max_bucket)
            total += predict_country(view, idx, model, thr, topn, mf, cf)
            print(f"[{c}] done in {time.time()-tc:.1f}s")
    print(f"\nWROTE {total:,} rows -> {config.MATCHING_OUT}")
    print(f"                       {config.CANDIDATE_OUT}")


if __name__ == "__main__":
    main()

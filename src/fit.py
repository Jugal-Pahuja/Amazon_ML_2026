"""Fit the matcher end-to-end, memory-efficiently.

Flow:
  for each country (train split):
      build CountryView + blocking index -> collect labeled candidate pairs
      (val split) -> collect candidate features + truth
      free the view/index before the next country (peak memory ~ one country)
  train one model on all countries' pairs
  predict on held-out val candidates, sweep thresholds -> pick best macro F_0.5
  save {model, threshold, topn, max_bucket, feature_names}

One model across countries generalizes to the unseen test country (France):
features are country-agnostic string similarities.
"""
import os, time, random, pickle, gc, argparse
from collections import defaultdict
import numpy as np

import config
import data as D
import pipeline as P
import features as F
import metrics as M
from sklearn.ensemble import HistGradientBoostingClassifier


def gather_train(view, idx, gt, sample_per_country, neg_per_pos, topn, rng, log):
    s1_ids = [e for e in view.s1_id if not D.is_val(e, config_val_pct)]
    sample = rng.sample(s1_ids, min(sample_per_country, len(s1_ids)))
    sp = []; cp = []; lab = []
    n_pos = n_neg = 0
    for eid in sample:
        p = view.s1_pos[eid]
        cand, _ = P.candidates_for_s1(idx, view, p, topn)
        if len(cand) == 0:
            continue
        true = gt.get(eid, frozenset())
        pos = [c for c in cand if view.pool_id[c] in true]
        neg = [c for c in cand if view.pool_id[c] not in true]
        rng.shuffle(neg)
        keep = max(neg_per_pos, neg_per_pos * len(pos))
        neg = neg[:keep]
        for c in pos: sp.append(p); cp.append(c); lab.append(1)
        for c in neg: sp.append(p); cp.append(c); lab.append(0)
        n_pos += len(pos); n_neg += len(neg)
    X = P.compute_features(view, sp, cp) if sp else np.empty((0, F.N_FEATURES), np.float32)
    log(f"  [train:{view.country}] sampled={len(sample):,} pos={n_pos:,} neg={n_neg:,}")
    return X, np.array(lab, dtype=np.int8)


def gather_val(view, idx, gt, max_val, topn, log):
    val_ids = [e for e in view.s1_id if D.is_val(e, config_val_pct)]
    if len(val_ids) > max_val:
        val_ids = val_ids[:max_val]
    sp = []; cp = []; owner = []; cid = []
    for eid in val_ids:
        p = view.s1_pos[eid]
        cand, _ = P.candidates_for_s1(idx, view, p, topn)
        for c in cand:
            sp.append(p); cp.append(c); owner.append(eid); cid.append(view.pool_id[c])
    X = P.compute_features(view, sp, cp) if sp else np.empty((0, F.N_FEATURES), np.float32)
    log(f"  [val:{view.country}] entities={len(val_ids):,} candidates={len(sp):,}")
    return X, owner, cid, val_ids


config_val_pct = 5  # module-level so gather_* can reference it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-per-country", type=int, default=80000)
    ap.add_argument("--max-val-per-country", type=int, default=15000)
    ap.add_argument("--neg-per-pos", type=int, default=config.NEG_PER_POS)
    ap.add_argument("--topn", type=int, default=120)
    ap.add_argument("--max-bucket", type=int, default=config.MAX_BUCKET)
    ap.add_argument("--val-pct", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(config.WORK_DIR, "model.pkl"))
    args = ap.parse_args()
    global config_val_pct
    config_val_pct = args.val_pct

    random.seed(0); np.random.seed(0)
    rng = random.Random(1)
    log = lambda *a: print(*a, flush=True)

    t0 = time.time()
    s1 = D.load_source(config.TRAIN_SOURCE1, os.path.join(config.WORK_DIR, "tr_s1.pkl"))
    s2 = D.load_source(config.TRAIN_SOURCE2, os.path.join(config.WORK_DIR, "tr_s2.pkl"))
    s3 = D.load_source(config.TRAIN_SOURCE3, os.path.join(config.WORK_DIR, "tr_s3.pkl"))
    gt = D.load_ground_truth(config.TRAIN_GT)
    countries = sorted(set(s1.ctry))
    log(f"data loaded {time.time()-t0:.1f}s; countries={countries}")

    train_X = []; train_y = []
    val_X = []; val_owner = []; val_cid = []
    val_truth = {}; val_ids_all = []
    # build all country views first, then free the raw sources: holding
    # views (~2.5GB total) is much cheaper than sources (~4GB) during the
    # per-country index builds (~3GB each)
    views = {}
    for c in countries:
        views[c] = P.CountryView(c, s1, s2, s3)
        log(f"[{c}] {views[c]}")
    del s1, s2, s3; gc.collect()
    log(f"sources freed after view build ({time.time()-t0:.1f}s)")

    for c in countries:
        tc = time.time()
        view = views[c]; views[c] = None
        idx = P.build_index(view, args.max_bucket, log=log)
        Xtr, ytr = gather_train(view, idx, gt, args.sample_per_country,
                                args.neg_per_pos, args.topn, rng, log)
        Xv, owner, cid, vids = gather_val(view, idx, gt, args.max_val_per_country,
                                          args.topn, log)
        train_X.append(Xtr); train_y.append(ytr)
        val_X.append(Xv); val_owner.extend(owner); val_cid.extend(cid)
        for eid in vids:
            val_truth[eid] = set(gt.get(eid, frozenset()))
        val_ids_all.extend(vids)
        del view, idx; gc.collect()
        log(f"[{c}] done {time.time()-tc:.1f}s")
    del views; gc.collect()

    X = np.vstack(train_X); y = np.concatenate(train_y)
    log(f"\ntraining set: X={X.shape} pos_rate={y.mean():.3f}")
    clf = HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.08, max_leaf_nodes=63,
        min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, random_state=0)
    tfit = time.time()
    clf.fit(X, y)
    log(f"model fit in {time.time()-tfit:.1f}s n_iter={clf.n_iter_}")

    # validation predictions
    valX = np.vstack(val_X) if val_X else np.empty((0, F.N_FEATURES), np.float32)
    log(f"val candidates: {valX.shape[0]:,}")
    proba = clf.predict_proba(valX)[:, 1] if len(valX) else np.empty(0)
    by_eid = defaultdict(list)
    for eid, cid, pr in zip(val_owner, val_cid, proba):
        by_eid[eid].append((cid, float(pr)))

    thresholds = [0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.93,0.95,0.96,0.97,0.98,0.99,0.995]
    log("\n thr    macroF0.5   microP   microR   microF0.5")
    best = (0.5, -1)
    for thr in thresholds:
        preds = {eid: {cid for cid, pr in by_eid.get(eid, []) if pr >= thr}
                 for eid in val_ids_all}
        mac = M.macro_f05(preds, val_truth)["macro_f05"]
        mic = M.micro_stats(preds, val_truth)
        log(f" {thr:.2f}   {mac:.4f}     {mic['micro_precision']:.3f}    "
            f"{mic['micro_recall']:.3f}    {mic['micro_f05']:.4f}")
        if mac > best[1]:
            best = (thr, mac)
    log(f"\nBEST threshold={best[0]:.2f} macroF0.5={best[1]:.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"model": clf, "feature_names": F.FEATURE_NAMES,
                     "topn": args.topn, "max_bucket": args.max_bucket,
                     "threshold": best[0], "val_macro_f05": best[1]}, f)
    with open(os.path.join(config.WORK_DIR, "threshold.txt"), "w") as f:
        f.write(f"{best[0]}\n{best[1]}\n")
    log(f"saved model -> {args.out}")


if __name__ == "__main__":
    main()

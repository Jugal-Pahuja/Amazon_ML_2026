"""Process-parallel full-test prediction.

Phase A (parent): per country, build view + inverted index, generate candidates
for every S1, dump view pickle + candidate npz to work/par/, free memory.
Phase B (workers): a fresh ProcessPoolExecutor per country loads the dumped
view + candidates + model once per worker, scores S1 shards, writes shard TSVs.
Phase C (parent): concatenate shards into output/matching_results.tsv and
output/candidate_pairs.tsv, then remove work/par/.

Usage (from src/):
  python -u predict_par.py [--workers 5] [--threshold X] [--chunk 2000]
"""
import os, sys, time, pickle, shutil, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

import config
import data as D
import pipeline as P
import features as F

PAR_DIR = os.path.join(config.WORK_DIR, "par")


# ---------------- worker side ----------------

_W = {}


def worker_init(ci, model_path, thr):
    t0 = time.time()
    with open(os.path.join(PAR_DIR, f"view_{ci}.pkl"), "rb") as f:
        view = pickle.load(f)
    z = np.load(os.path.join(PAR_DIR, f"cand_{ci}.npz"))
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    _W.update(view=view, indptr=z["indptr"], indices=z["indices"],
              model=bundle["model"], thr=thr, ci=ci)
    print(f"[w{os.getpid()}] init country={ci} in {time.time()-t0:.1f}s", flush=True)


def worker_task(start, end):
    view = _W["view"]; indptr = _W["indptr"]; indices = _W["indices"]
    model = _W["model"]; thr = _W["thr"]; ci = _W["ci"]
    pool_id = view["pool_id"]; pool_nn = view["pool_nn"]
    pool_na = view["pool_na"]; pool_fl = view["pool_fl"]
    s1_id = view["s1_id"]; s1_nn = view["s1_nn"]
    s1_na = view["s1_na"]; s1_fl = view["s1_fl"]

    m_path = os.path.join(PAR_DIR, f"sh_m_{ci}_{start}.tsv")
    c_path = os.path.join(PAR_DIR, f"sh_c_{ci}_{start}.tsv")
    rows_c = []
    X_parts = []; owner = []; cids_flat = []
    for sp in range(start, end):
        lo, hi = int(indptr[sp]), int(indptr[sp + 1])
        cand = indices[lo:hi]
        cids = [pool_id[c] for c in cand]
        rows_c.append(s1_id[sp] + "\t" + ",".join(cids) + "\n")
        if len(cand):
            pre = F.precompute(s1_nn[sp], s1_na[sp], s1_fl[sp])
            local = sp - start
            for cp, cid in zip(cand, cids):
                X_parts.append(F.pair_features(pre, pool_nn[cp], pool_na[cp], pool_fl[cp]))
                owner.append(local); cids_flat.append(cid)

    matched = [[] for _ in range(end - start)]
    if X_parts:
        X = np.asarray(X_parts, dtype=np.float32)
        proba = model.predict_proba(X)[:, 1]
        for i in np.nonzero(proba >= thr)[0]:
            matched[owner[i]].append(cids_flat[i])
    rows_m = [s1_id[start + i] + "\t" + ",".join(matched[i]) + "\n"
              for i in range(end - start)]

    with open(m_path, "w", encoding="utf-8") as f:
        f.writelines(rows_m)
    with open(c_path, "w", encoding="utf-8") as f:
        f.writelines(rows_c)
    return start, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(config.WORK_DIR, "model.pkl"))
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--thr-file", default=os.path.join(config.WORK_DIR, "threshold.txt"))
    ap.add_argument("--workers", type=int, default=max(1, min(5, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--skip-gen", action="store_true",
                    help="reuse view/cand dumps in work/par/ (phase A already done)")
    args = ap.parse_args()

    thr = args.threshold
    if thr is None and os.path.exists(args.thr_file):
        with open(args.thr_file) as f:
            thr = float(f.readline().strip())
    if thr is None:
        thr = config.DEFAULT_THRESHOLD

    os.makedirs(PAR_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    t_all = time.time()

    # ---- Phase A: countries + candidate generation ----
    meta_path = os.path.join(PAR_DIR, "meta.pkl")
    if args.skip_gen and os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta, gen_chunk = pickle.load(f)
        if gen_chunk != args.chunk:
            sys.exit(f"--chunk {args.chunk} != chunk used at generation ({gen_chunk}); rerun without --skip-gen")
        print(f"skip-gen: reusing {meta}")
    else:
        with open(args.model, "rb") as f:
            bundle = pickle.load(f)
        topn = bundle["topn"]; max_bucket = bundle["max_bucket"]
        print(f"model: topn={topn} max_bucket={max_bucket} thr={thr}", flush=True)

        t0 = time.time()
        s1 = D.load_source(config.TEST_SOURCE1, os.path.join(config.WORK_DIR, "te_s1.pkl"))
        s2 = D.load_source(config.TEST_SOURCE2, os.path.join(config.WORK_DIR, "te_s2.pkl"))
        s3 = D.load_source(config.TEST_SOURCE3, os.path.join(config.WORK_DIR, "te_s3.pkl"))
        print(f"test data loaded {time.time()-t0:.1f}s: "
              f"S1={len(s1):,} S2={len(s2):,} S3={len(s3):,}", flush=True)

        countries = sorted(set(s1.ctry))
        print("countries:", countries, flush=True)
        # build all views first, then free raw sources (views ~2.5GB total vs
        # sources ~4GB) so each country's index build has maximum headroom
        views = {}
        for c in countries:
            views[c] = P.CountryView(c, s1, s2, s3)
            print(f"[{c}] {views[c]}", flush=True)
        del s1, s2, s3
        import gc; gc.collect()
        print(f"sources freed after view build ({time.time()-t0:.1f}s)", flush=True)

        meta = []
        for ci, c in enumerate(countries):
            tc = time.time()
            view = views[c]; views[c] = None
            idx = P.build_index(view, max_bucket)
            print(f"[{c}] index built {time.time()-tc:.1f}s; generating candidates...", flush=True)

            n = len(view.s1_id)
            indptr = np.zeros(n + 1, dtype=np.int64)
            idx_parts = []
            for sp in range(n):
                cand, _ = P.candidates_for_s1(idx, view, sp, topn)
                idx_parts.append(cand.astype(np.int32))
                indptr[sp + 1] = indptr[sp] + len(cand)
                if (sp + 1) % 50000 == 0:
                    print(f"  [{c}] cand {sp+1:,}/{n:,} ({time.time()-tc:.0f}s)", flush=True)
            indices = np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.int32)
            del idx_parts
            np.savez(os.path.join(PAR_DIR, f"cand_{ci}.npz"), indptr=indptr, indices=indices)

            vdump = {k: getattr(view, k) for k in
                     ("s1_id", "s1_nn", "s1_na", "s1_fl", "pool_id", "pool_nn", "pool_na", "pool_fl")}
            with open(os.path.join(PAR_DIR, f"view_{ci}.pkl"), "wb") as f:
                pickle.dump(vdump, f, protocol=4)
            print(f"[{c}] candidates={len(indices):,} dumped in {time.time()-tc:.1f}s", flush=True)
            meta.append({"ci": ci, "country": c, "n_s1": n})
            del view, idx, vdump, indptr, indices
            import gc; gc.collect()
        del views
        import gc; gc.collect()
        with open(meta_path, "wb") as f:
            pickle.dump((meta, args.chunk), f)

    # ---- Phase B: parallel scoring per country ----
    for m in meta:
        ci = m["ci"]; c = m["country"]; n = m["n_s1"]
        tc = time.time()
        tasks = [(s, min(s + args.chunk, n)) for s in range(0, n, args.chunk)]
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=worker_init,
                                 initargs=(ci, args.model, thr)) as ex:
            futs = [ex.submit(worker_task, s, e) for s, e in tasks]
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    print(f"  [{c}] shards {done}/{len(tasks)} ({time.time()-tc:.0f}s)", flush=True)
        print(f"[{c}] scored in {time.time()-tc:.1f}s", flush=True)

    # ---- Phase C: merge shards ----
    total = 0
    with open(config.MATCHING_OUT, "w", encoding="utf-8") as mf, \
         open(config.CANDIDATE_OUT, "w", encoding="utf-8") as cf:
        mf.write("source1_entity_id\tmatched_entity_ids\n")
        cf.write("source1_entity_id\tcandidate_entity_ids\n")
        for m in meta:
            ci = m["ci"]; n = m["n_s1"]
            starts = list(range(0, n, args.chunk))
            for s in starts:
                with open(os.path.join(PAR_DIR, f"sh_m_{ci}_{s}.tsv"), encoding="utf-8") as f:
                    shutil.copyfileobj(f, mf)
                with open(os.path.join(PAR_DIR, f"sh_c_{ci}_{s}.tsv"), encoding="utf-8") as f:
                    shutil.copyfileobj(f, cf)
            total += n
    print(f"\nWROTE {total:,} rows in {time.time()-t_all:.0f}s total")
    print(f"  {config.MATCHING_OUT}")
    print(f"  {config.CANDIDATE_OUT}")
    shutil.rmtree(PAR_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()

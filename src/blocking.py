"""Candidate generation (blocking).

Strategy (from EDA): matches always share a country, and the address is the most
reliable signal (addr token-Jaccard==0 for only ~4.5% of true matches vs ~14% for
names). We therefore partition by country and build a CSR inverted index over
discriminative keys:
  - name content tokens (legal suffixes removed)
  - a sorted-name key (catches exact / reordered names)
  - address tokens (incl. house numbers, which are highly discriminative)

Keys whose document frequency exceeds MAX_BUCKET are dropped as non-discriminative
(e.g. "road", "delhi"). Each kept key is weighted by IDF; a query accumulates IDF
over shared keys and keeps the top-N candidates. Queries use NumPy (unique +
bincount on a small candidate set) so they stay fast single-threaded.
"""
import math
from collections import defaultdict

import numpy as np

import normalize as N

MIN_TOKEN_LEN = 3


def _strip_zeros(t: str) -> str:
    """Normalize a numeric token by stripping leading zeros (0721 -> 721)."""
    s = t.lstrip("0")
    return s if s else "0"


def record_keys(nn: str, na: str):
    """Blocking keys for one record, given normalized name (nn) and address (na).

    Keys:
      n:<tok>            name content token (legal suffixes removed)
      ns:<sorted>        sorted name content tokens (exact/reordered names)
      a:<tok>            address token (incl. house number, abbrev-normalized)
      h:<num>|<alpha>    composite house-number x locality token -- the key that
                         rescues cross-script / heavy-abbreviation India matches,
                         where the bare house number is too common city-wide and
                         the locality token alone is dropped as non-discriminative.
    """
    keys = []
    ctoks = [t for t in nn.split() if t not in N.NAME_NOISE and len(t) >= MIN_TOKEN_LEN]
    for t in ctoks:
        keys.append("n:" + t)
    if len(ctoks) >= 2:
        keys.append("ns:" + "|".join(sorted(ctoks)))

    atoks = na.split()
    house = []
    alpha = []
    for t in atoks:
        if len(t) < MIN_TOKEN_LEN:
            # keep short numeric tokens as house numbers (e.g. "12")
            if t.isdigit():
                house.append(_strip_zeros(t))
            continue
        keys.append("a:" + t)
        if t.isdigit():
            house.append(_strip_zeros(t))
        else:
            alpha.append(t)
    # composite house-number x locality keys (bounded to avoid explosion)
    if house:
        for h in set(house):
            for a in alpha[:12]:
                keys.append(f"h:{h}|{a}")
    return keys


class InvertedIndex:
    """CSR inverted index: key -> postings (record positions), IDF-weighted."""

    def __init__(self, key2tid, indptr, indices, idf, n_pool):
        self.key2tid = key2tid
        self.indptr = indptr
        self.indices = indices
        self.idf = idf
        self.n_pool = n_pool

    def __len__(self):
        return len(self.key2tid)


def build_index(pool_nn, pool_na, max_bucket, min_df=1, log=print):
    n = len(pool_nn)
    df = defaultdict(int)
    for i in range(n):
        ks = set(record_keys(pool_nn[i], pool_na[i]))
        for k in ks:
            df[k] += 1
    kept = {k: v for k, v in df.items() if v <= max_bucket and v >= min_df}
    key2tid = {k: t for t, k in enumerate(kept)}
    ntok = len(key2tid)
    df_arr = np.zeros(ntok, dtype=np.int64)
    for k, t in key2tid.items():
        df_arr[t] = kept[k]
    idf = np.log(1.0 + n / np.maximum(df_arr, 1)).astype(np.float32)

    indptr = np.zeros(ntok + 1, dtype=np.int64)
    np.cumsum(df_arr, out=indptr[1:])
    indices = np.empty(indptr[-1], dtype=np.int32)
    pos = indptr[:-1].copy()

    for i in range(n):
        seen = set()
        for k in record_keys(pool_nn[i], pool_na[i]):
            t = key2tid.get(k)
            if t is None or t in seen:
                continue
            seen.add(t)
            indices[pos[t]] = i
            pos[t] += 1
    log(f"[blocking] pool={n:,} kept_keys={ntok:,} postings={indices.size:,} "
        f"(dropped {len(df)-ntok:,} keys > max_bucket={max_bucket})")
    return InvertedIndex(key2tid, indptr, indices, idf, n)


def query_candidates(idx: InvertedIndex, nn, na, topn, max_keys=30):
    """Return (cand_positions, cand_scores) for one S1 record."""
    keys = set(record_keys(nn, na))
    tids = [idx.key2tid[k] for k in keys if k in idx.key2tid]
    if not tids:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    if len(tids) > max_keys:
        tids.sort(key=lambda t: idx.idf[t], reverse=True)
        tids = tids[:max_keys]
    parts = []
    wparts = []
    indptr = idx.indptr; indices = idx.indices; idf = idx.idf
    for t in tids:
        a, b = indptr[t], indptr[t + 1]
        parts.append(indices[a:b])
        wparts.append(idf[t])
    cand = np.concatenate(parts)
    w = np.repeat(np.array(wparts, dtype=np.float32),
                  [indptr[t + 1] - indptr[t] for t in tids])
    uniq, inv = np.unique(cand, return_inverse=True)
    sc = np.bincount(inv, weights=w).astype(np.float32)
    if topn and len(uniq) > topn:
        part = np.argpartition(sc, -topn)[-topn:]
        uniq = uniq[part]; sc = sc[part]
    order = np.argsort(-sc)
    return uniq[order], sc[order]


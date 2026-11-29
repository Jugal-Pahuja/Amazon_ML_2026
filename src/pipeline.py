"""Shared pipeline helpers: per-country views, candidate generation, feature batch."""
import numpy as np

import blocking as B
import features as F


class CountryView:
    """S1 records and the S2+S3 candidate pool for one country (normalized)."""

    def __init__(self, country, s1, s2, s3):
        self.country = country
        # pool = S2 + S3
        pool_id = []; pool_nn = []; pool_na = []; pool_fl = []
        for src in (s2, s3):
            for i in range(len(src.ids)):
                if src.ctry[i] == country:
                    pool_id.append(src.ids[i]); pool_nn.append(src.name[i])
                    pool_na.append(src.addr[i]); pool_fl.append(src.flags[i])
        self.pool_id = pool_id; self.pool_nn = pool_nn
        self.pool_na = pool_na; self.pool_fl = pool_fl
        self.pool_pos = {e: i for i, e in enumerate(pool_id)}

        # S1
        s1_id = []; s1_nn = []; s1_na = []; s1_fl = []; s1_pos = {}
        for i in range(len(s1.ids)):
            if s1.ctry[i] == country:
                s1_pos[s1.ids[i]] = len(s1_id)
                s1_id.append(s1.ids[i]); s1_nn.append(s1.name[i])
                s1_na.append(s1.addr[i]); s1_fl.append(s1.flags[i])
        self.s1_id = s1_id; self.s1_nn = s1_nn
        self.s1_na = s1_na; self.s1_fl = s1_fl; self.s1_pos = s1_pos

    def __repr__(self):
        return f"CountryView({self.country}: S1={len(self.s1_id):,} pool={len(self.pool_id):,})"


def build_index(view, max_bucket, log=print):
    return B.build_index(view.pool_nn, view.pool_na, max_bucket, log=log)


def candidates_for_s1(idx, view, s1_position, topn, max_keys=30):
    """Return candidate pool positions for one S1 position."""
    cand, score = B.query_candidates(
        idx, view.s1_nn[s1_position], view.s1_na[s1_position], topn, max_keys)
    return cand, score


def compute_features(view, s1_positions, cand_positions, out=None):
    """Feature matrix for aligned (s1_position, cand_position) arrays.

    Pairs are expected grouped by S1 (all candidates for one S1 consecutive),
    which lets us precompute the S1 side once per entity. A last-value cache also
    handles the ungrouped case correctly, just with more recomputation.
    """
    n = len(s1_positions)
    if out is None:
        out = np.empty((n, F.N_FEATURES), dtype=np.float32)
    s1_nn = view.s1_nn; s1_na = view.s1_na; s1_fl = view.s1_fl
    p_nn = view.pool_nn; p_na = view.pool_na; p_fl = view.pool_fl
    last_sp = -1; pre = None
    for k in range(n):
        sp = s1_positions[k]
        if sp != last_sp:
            pre = F.precompute(s1_nn[sp], s1_na[sp], s1_fl[sp])
            last_sp = sp
        cp = cand_positions[k]
        out[k] = F.pair_features(pre, p_nn[cp], p_na[cp], p_fl[cp])
    return out

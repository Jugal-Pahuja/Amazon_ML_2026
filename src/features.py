"""Per-pair feature extraction for the matching model (performance-tuned).

Profiling showed character-3-gram Jaccard (esp. on long addresses, ~57 us/pair)
and WRatio-subsumed ratios dominated cost, and that the S1 side was recomputed
for every one of its ~120 candidates. So we:
  - precompute the S1-side token/content/house-number sets once per entity
    (precompute()), and
  - keep a lean, non-redundant feature set: token & content Jaccard/cosine,
    rapidfuzz WRatio + token_set + Jaro-Winkler, house-number overlap, combined
    Jaccard, length ratios, and the native-script / domain / empty-address flags.
Character-level typos are still captured by WRatio + Jaro-Winkler.

Cross-script: when the candidate name is native-script, name similarity is ~0 by
construction (unidecode vowels diverge), so the native flags let the model lean
on the address, which stays Latin.
"""
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

import data as D
from normalize import NAME_NOISE

FEATURE_NAMES = [
    # name
    "name_tok_jacc", "name_tok_cos", "name_content_jacc",
    "name_wratio", "name_token_set", "name_jw", "name_len_ratio",
    # address
    "addr_tok_jacc", "addr_tok_cos",
    "addr_wratio", "addr_token_set", "addr_jw", "addr_len_ratio",
    # structural
    "house_overlap", "combined_tok_jacc", "name_x_addr", "best_sim",
    # flags
    "f_name_native", "f_addr_native", "f_name_domain",
    "f_addr_empty_s2", "f_addr_empty_s1", "f_both_addr_present",
]
N_FEATURES = len(FEATURE_NAMES)


def _jacc(a, b):
    if not a and not b:
        return 0.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def _cos(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / ((len(a) * len(b)) ** 0.5)


def _lenr(la, lb):
    if la == 0 and lb == 0:
        return 1.0
    m = la if la > lb else lb
    return (la if la < lb else lb) / m if m else 0.0


def precompute(nn, na, fl):
    """Precompute the S1 side (reused across all of an entity's candidates)."""
    n = set(nn.split()) if nn else set()
    a = set(na.split()) if na else set()
    c = {t for t in n if t not in NAME_NOISE}
    hn = {t for t in a if t.isdigit()}
    return (nn, na, fl, n, a, c, hn, n | a, len(nn), len(na))


def pair_features(pre, nn2, na2, fl2):
    """Feature vector for one (precomputed S1, candidate) pair."""
    nn1, na1, fl1, n1, a1, c1, hn1, comb1, ln1, la1 = pre

    n2 = set(nn2.split()) if nn2 else set()
    a2 = set(na2.split()) if na2 else set()
    c2 = {t for t in n2 if t not in NAME_NOISE}
    hn2 = {t for t in a2 if t.isdigit()}

    name_tok_jacc = _jacc(n1, n2)
    addr_tok_jacc = _jacc(a1, a2)
    house_overlap = _jacc(hn1, hn2) if (hn1 or hn2) else 0.0
    combined = _jacc(comb1, n2 | a2)

    name_wratio = fuzz.WRatio(nn1, nn2)
    has_a = bool(na1) and bool(na2)
    addr_wratio = fuzz.WRatio(na1, na2) if has_a else 0.0
    best_sim = name_wratio if name_wratio > addr_wratio else addr_wratio

    f2_native = 1.0 if fl2 & D.F_NAME_NATIVE else 0.0
    return [
        name_tok_jacc, _cos(n1, n2), _jacc(c1, c2),
        name_wratio, fuzz.token_set_ratio(nn1, nn2),
        JaroWinkler.similarity(nn1, nn2), _lenr(ln1, len(nn2)),

        addr_tok_jacc, _cos(a1, a2),
        addr_wratio,
        fuzz.token_set_ratio(na1, na2) if has_a else 0.0,
        JaroWinkler.similarity(na1, na2) if has_a else 0.0,
        _lenr(la1, len(na2)),

        house_overlap, combined, name_tok_jacc * addr_tok_jacc, best_sim,

        f2_native,
        1.0 if fl2 & D.F_ADDR_NATIVE else 0.0,
        1.0 if (fl1 | fl2) & D.F_NAME_DOMAIN else 0.0,
        1.0 if fl2 & D.F_ADDR_EMPTY else 0.0,
        1.0 if fl1 & D.F_ADDR_EMPTY else 0.0,
        1.0 if not (fl1 & D.F_ADDR_EMPTY) and not (fl2 & D.F_ADDR_EMPTY) else 0.0,
    ]


def pair_features_raw(nn1, na1, fl1, nn2, na2, fl2):
    """Convenience wrapper (no precompute) — used in tests / one-off scoring."""
    return pair_features(precompute(nn1, na1, fl1), nn2, na2, fl2)

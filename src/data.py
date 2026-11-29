"""Data loading + normalization caching.

Loads each source into columnar Python lists (memory-friendly) with normalized
name/address strings and a per-record flag bitmask. Cached to disk (pickle) so
validation and prediction runs don't re-normalize the multi-million-row files.
"""
import csv, os, pickle
import normalize as N

csv.field_size_limit(10 ** 7)

# flag bits
F_NAME_NATIVE = 1
F_ADDR_NATIVE = 2
F_NAME_DOMAIN = 4
F_ADDR_EMPTY = 8


def _norm_name(name: str) -> str:
    return N.norm_text(name)


def _norm_addr(addr: str) -> str:
    if not addr or not addr.strip():
        return ""
    return " ".join(N.addr_tokens(addr))


def _flags(name: str, addr: str) -> int:
    f = 0
    if N.is_native_script(name): f |= F_NAME_NATIVE
    if N.is_native_script(addr): f |= F_ADDR_NATIVE
    if N.is_domain_or_handle(name): f |= F_NAME_DOMAIN
    if not addr.strip(): f |= F_ADDR_EMPTY
    return f


class SourceData:
    """Columnar store for one source file."""
    __slots__ = ("ids", "name", "addr", "ctry", "flags")

    def __init__(self, ids, name, addr, ctry, flags):
        self.ids = ids; self.name = name; self.addr = addr
        self.ctry = ctry; self.flags = flags

    def __len__(self):
        return len(self.ids)


def load_source(path: str, cache: str = None) -> SourceData:
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    ids = []; name = []; addr = []; ctry = []; flags = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t"); next(r)
        for row in r:
            if len(row) < 4:
                row = row + [""] * (4 - len(row))
            eid, nm, ad, c = row[0], row[1], row[2], row[3]
            ids.append(eid)
            name.append(_norm_name(nm))
            addr.append(_norm_addr(ad))
            ctry.append(c)
            flags.append(_flags(nm, ad))
    sd = SourceData(ids, name, addr, ctry, flags)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(sd, f, protocol=4)
    return sd


def load_ground_truth(path: str) -> dict:
    """s1_id -> frozenset(matched ids)."""
    gt = {}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t"); next(r)
        for row in r:
            s1 = row[0]
            matched = row[1] if len(row) > 1 else ""
            ids = [x for x in matched.split(",") if x]
            gt[s1] = frozenset(ids)
    return gt


def iter_ground_truth(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t"); next(r)
        for row in r:
            s1 = row[0]
            matched = row[1] if len(row) > 1 else ""
            yield s1, [x for x in matched.split(",") if x]


def eid_num(eid: str) -> int:
    """Stable integer from an entity_id like 'S1-925783039'."""
    try:
        return int(eid.split("-", 1)[1])
    except (IndexError, ValueError):
        return 0


def is_val(eid: str, val_pct: int = 5) -> bool:
    """Deterministic train/val split on the id number (disjoint, reproducible)."""
    return (eid_num(eid) % 100) < val_pct

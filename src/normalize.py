"""Text normalization for business names and addresses.

Design notes (from EDA):
- S1 is 100% Latin and clean; S2/S3 contain typos, ALL-CAPS, social handles,
  domains, legal-suffix noise, and native Indic scripts (~6.6% of matches).
- Matched pairs always share a country, and addresses stay Latin even when the
  name is in a native script -> address is the reliable cross-script signal.
- unidecode transliterates Indic -> Latin but vowels diverge from S1's
  transliteration, so name similarity across scripts is weak by design; we expose
  a native-script flag so the model can lean on the address instead.
"""
import re
import unicodedata
from unidecode import unidecode

# Legal / organizational suffixes and pure stop-words in business names.
# Deliberately minimal: business-type words like "enterprises", "group",
# "international" are often the discriminating token, so we keep them.
NAME_NOISE = {
    "pvt", "private", "ltd", "limited", "llp", "llc", "inc", "incorporated",
    "corp", "corporation", "co", "company", "plc", "gmbh", "srl", "sarl", "sa",
    "lp", "pc", "pllc", "dba", "the", "and", "of", "india", "usa",
}

# Common abbreviation -> canonical token maps (applied to both sides).
ADDR_ABBREV = {
    "road": "rd", "street": "st", "st": "st", "lane": "ln", "drive": "dr",
    "avenue": "ave", "av": "ave", "boulevard": "blvd", "court": "ct",
    "place": "pl", "terrace": "ter", "highway": "hwy", "circle": "cir",
    "parkway": "pkwy", "square": "sq", "apartment": "apt", "apt": "apt",
    "building": "bldg", "floor": "flr", "number": "no", "no": "no",
    "sector": "sec", "phase": "ph", "block": "blk", "near": "nr",
    "behind": "behnd", "opposite": "opp", "district": "dist", "taluka": "tq",
    "village": "vill", "post": "po", "police": "ps", "station": "stn",
    "marg": "marg", "nagar": "nagar", "chowk": "chowk", "road": "rd",
    "sadar": "sadar", "colony": "col", "extension": "ext",
}

US_STATES = {
    "alabama":"al","alaska":"ak","arizona":"az","arkansas":"ar","california":"ca",
    "colorado":"co","connecticut":"ct","delaware":"de","florida":"fl","georgia":"ga",
    "hawaii":"hi","idaho":"id","illinois":"il","indiana":"in","iowa":"ia","kansas":"ks",
    "kentucky":"ky","louisiana":"la","maine":"me","maryland":"md","massachusetts":"ma",
    "michigan":"mi","minnesota":"mn","mississippi":"ms","missouri":"mo","montana":"mt",
    "nebraska":"ne","nevada":"nv","new hampshire":"nh","new jersey":"nj","new mexico":"nm",
    "new york":"ny","north carolina":"nc","north dakota":"nd","ohio":"oh","oklahoma":"ok",
    "oregon":"or","pennsylvania":"pa","rhode island":"ri","south carolina":"sc",
    "south dakota":"sd","tennessee":"tn","texas":"tx","utah":"ut","vermont":"vt",
    "virginia":"va","washington":"wa","west virginia":"wv","wisconsin":"wi","wyoming":"wy",
}
IN_STATES = {
    "maharashtra":"mh","west bengal":"wb","delhi":"dl","new delhi":"dl",
    "tamil nadu":"tn","karnataka":"ka","telangana":"tg","andhra pradesh":"ap",
    "gujarat":"gj","rajasthan":"rj","uttar pradesh":"up","madhya pradesh":"mp",
    "kerala":"kl","punjab":"pb","haryana":"hr","bihar":"br","odisha":"or",
    "assam":"as","chhattisgarh":"cg","jharkhand":"jh","goa":"ga",
}
STATE_MAP = {**US_STATES, **IN_STATES}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_WS = re.compile(r"\s+")
_HAS_NATIVE = re.compile(r"[^\x00-\x7f]")
_DOMAIN = re.compile(r"(https?:\/\/|www\.|\.(com|net|org|in|co|io|biz|info|us)\b)")
_HANDLE = re.compile(r"^[#@]")


def to_latin(s: str) -> str:
    """Transliterate any script to ASCII (accent stripping + Indic->Latin)."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = unidecode(s)
    return s


def norm_text(s: str) -> str:
    """Lowercased, ASCII, punctuation->space, whitespace collapsed."""
    if not s:
        return ""
    s = to_latin(s).lower()
    s = _NON_ALNUM.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def norm_tokens(s: str) -> list:
    t = norm_text(s)
    return t.split() if t else []


def map_tokens(toks) -> list:
    """Apply abbreviation + state canonicalization to a token list."""
    out = []
    for t in toks:
        out.append(ADDR_ABBREV.get(t, t))
    return out


def addr_tokens(s: str) -> list:
    """Normalized address tokens with abbreviations canonicalized."""
    if not s:
        return []
    toks = norm_tokens(s)
    # multi-word state names -> abbrev (e.g., "west bengal" -> wb)
    joined = " ".join(toks)
    for full, ab in STATE_MAP.items():
        if " " in full:
            joined = joined.replace(full, ab)
    toks = [ADDR_ABBREV.get(t, STATE_MAP.get(t, t)) for t in joined.split()]
    return toks


def name_content_tokens(s: str) -> list:
    """Name tokens with legal/generic noise removed (for blocking keys)."""
    return [t for t in norm_tokens(s) if t not in NAME_NOISE and len(t) >= 2]


def house_numbers(s: str) -> list:
    """Alphanumeric tokens containing a digit, from an address (e.g. 721/5 -> 721,5)."""
    if not s:
        return []
    raw = to_latin(s).lower()
    nums = re.findall(r"\d+", raw)
    return nums


def char_ngrams(s: str, n: int) -> set:
    """Character n-grams of a normalized string (with boundary padding)."""
    t = norm_text(s).replace(" ", "")
    if len(t) < n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def is_native_script(s: str) -> bool:
    """True if the original string contains non-ASCII (e.g. Indic) characters."""
    return bool(s) and bool(_HAS_NATIVE.search(s))


def is_domain_or_handle(s: str) -> bool:
    if not s:
        return False
    sl = s.strip().lower()
    return bool(_HANDLE.match(sl) or _DOMAIN.search(sl))

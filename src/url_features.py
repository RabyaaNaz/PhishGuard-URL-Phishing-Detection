import math
import re
from urllib.parse import unquote, urlsplit

PATH_WORDS = ["login", "signin", "verify", "secure", "account", "update", "confirm",
              "password", "bank", "wallet", "webscr", "auth", "billing", "support",
              "recover", "validate"]
EXT_RE = re.compile(r"\.(php|asp|aspx|jsp|html|htm|cgi)$", re.I)


def _entropy(s):
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / len(s)) * math.log2(c / len(s)) for c in counts.values())


def url_features(url):
    u = str(url).strip()
    if "://" not in u:
        u = "http://" + u
    p = urlsplit(u)
    path = unquote(p.path or "")
    query = p.query or ""
    segs = [x for x in path.split("/") if x]
    last = segs[-1] if segs else ""
    low = (path + "?" + query).lower()
    try:
        has_port = int(p.port is not None)
    except ValueError:
        has_port = 1
    return {
        "url_len": len(u),
        "path_len": len(path),
        "query_len": len(query),
        "n_segments": len(segs),
        "n_params": query.count("="),
        "path_digit_ratio": sum(c.isdigit() for c in path) / max(len(path), 1),
        "path_entropy": _entropy(path),
        "n_path_words": sum(w in low for w in PATH_WORDS),
        "has_script_ext": int(bool(EXT_RE.search(last))),
        "has_at": int("@" in u),
        "n_percent": u.count("%"),
        "has_ip_host": int(bool(re.fullmatch(r"[\d.]+", p.hostname or ""))),
        "has_port": has_port,
        "double_slash_in_path": int("//" in path),
        "longest_segment": max((len(x) for x in segs), default=0),
        "is_home": int(len(segs) == 0 and not query),
    }
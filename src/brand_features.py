import re

import tldextract

from src.features import EXTRA_BRANDS

_ext = tldextract.TLDExtract(suffix_list_urls=())
LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
BRAND_COLS = ["x_brand_in_sub", "x_brand_in_label", "x_brand_tokens"]

GENERIC = {
    "login", "signin", "secure", "verify", "account", "update", "online", "service", "support",
    "portal", "cloud", "store", "shop", "news", "help", "apps", "admin", "mobile", "money",
    "bank", "email", "mail", "media", "world", "group", "global", "digital", "network", "system",
    "systems", "solutions", "services", "design", "studio", "travel", "games", "music", "video",
    "software", "technology", "center", "health", "live", "free", "open", "smart", "official",
    "payment", "confirm", "password", "billing", "wallet", "alert", "recover", "validate",
}


def make_brand_tokens(brands):
    return {b for b in brands
            if b.isalpha() and b not in GENERIC and (len(b) >= 5 or b in set(EXTRA_BRANDS))}


def _tokens(text):
    return [p.translate(LEET) for p in re.split(r"[.\-_]+", str(text).lower()) if p]


def brand_features(hosts, brand_tokens):
    rows = []
    for h in hosts:
        p = _ext(str(h).lower())
        label_norm = p.domain.translate(LEET)
        sub_tokens = _tokens(p.subdomain)
        label_tokens = _tokens(p.domain)
        in_sub = int(any(t in brand_tokens and t != label_norm for t in sub_tokens))
        in_label = int(len(label_tokens) > 1 and any(t in brand_tokens for t in label_tokens))
        rows.append({
            "x_brand_in_sub": in_sub,
            "x_brand_in_label": in_label,
            "x_brand_tokens": sum(t in brand_tokens for t in label_tokens + sub_tokens),
        })
    import pandas as pd
    return pd.DataFrame(rows, columns=BRAND_COLS)
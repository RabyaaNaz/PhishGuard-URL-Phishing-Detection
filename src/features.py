import math
import re

import numpy as np
import pandas as pd
import tldextract
from rapidfuzz import fuzz, process

_ext = tldextract.TLDExtract(suffix_list_urls=())

# digits and symbols that attackers swap for letters
LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s",
                      "7": "t", "@": "a", "$": "s"})

KEYWORDS = ["login", "signin", "secure", "verify", "account", "update", "bank",
            "wallet", "support", "confirm", "payment", "webmail", "password",
            "billing", "service", "auth"]

# brands that are often impersonated (labels without the ending)
EXTRA_BRANDS = ["onlinesbi", "sbi", "sbicard", "hdfcbank", "icicibank", "axisbank",
                "kotak", "pnb", "bankofbaroda", "paytm", "phonepe", "irctc", "uidai",
                "incometax", "epfindia", "amazon", "flipkart", "paypal", "netflix",
                "microsoft", "apple", "google", "facebook", "instagram", "whatsapp",
                "coinbase", "metamask", "binance", "ledger", "trezor", "dropbox",
                "docusign", "linkedin", "outlook", "office365"]


def load_brands(path="data/tranco.csv", n=10000):
    """Brand names = the main word of the most popular domains."""
    tr = pd.read_csv(path, header=None, names=["rank", "domain"], nrows=n)
    labels, seen = [], set()
    for d in tr["domain"].dropna().str.lower():
        lab = _ext(d).domain
        if len(lab) >= 4 and lab not in seen:
            seen.add(lab)
            labels.append(lab)
    for lab in EXTRA_BRANDS:
        if lab not in seen:
            seen.add(lab)
            labels.append(lab)
    return labels


def _entropy(s):
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / len(s)) * math.log2(c / len(s)) for c in counts.values())


def lexical_features(hosts, brands):
    """Turn hostnames into numbers a model can learn from."""
    hosts = [str(h).lower() for h in hosts]
    parsed = [_ext(h) for h in hosts]
    labels = [p.domain for p in parsed]
    norm = [l.translate(LEET) for l in labels]
    brand_idx = {b: i for i, b in enumerate(brands)}

    # lookalike score: best similarity (0-100) to a DIFFERENT brand
    sim = np.zeros(len(labels))
    for start in range(0, len(labels), 2000):
        chunk = labels[start:start + 2000]
        m = np.array(process.cdist(chunk, brands, scorer=fuzz.ratio,
                                   dtype=np.uint8, workers=-1))
        for r, lab in enumerate(chunk):
            j = brand_idx.get(lab)
            if j is not None:
                m[r, j] = 0
        sim[start:start + len(chunk)] = m.max(axis=1)

    rows = []
    for h, p, lab, nl, sm in zip(hosts, parsed, labels, norm, sim):
        n_digits = sum(c.isdigit() for c in h)
        rows.append({
            "host_len": len(h),
            "n_dots": h.count("."),
            "n_hyphens": h.count("-"),
            "n_digits": n_digits,
            "digit_ratio": n_digits / max(len(h), 1),
            "n_subdomain_parts": len([x for x in p.subdomain.split(".") if x]),
            "label_len": len(lab),
            "label_entropy": _entropy(lab),
            "label_has_hyphen": int("-" in lab),
            "digit_between_letters": int(bool(re.search(r"[a-z][0-9][a-z]", lab))),
            "n_keywords": sum(k in h for k in KEYWORDS),
            "tld_len": len(p.suffix),
            "lookalike_score": sm,
            "leet_brand_match": int(nl != lab and nl in brand_idx),
        })
    return pd.DataFrame(rows)
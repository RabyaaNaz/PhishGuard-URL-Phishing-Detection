import random
import zlib
from urllib.parse import urlsplit

import tldextract

extractor = tldextract.TLDExtract(suffix_list_urls=())

NAMED = ["onlinesbi.com", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com",
         "paytm.com", "irctc.co.in", "uidai.gov.in", "incometax.gov.in", "flipkart.com",
         "amazon.in", "github.com", "instagram.com", "whatsapp.com", "netflix.com",
         "paypal.com", "microsoft.com", "dropbox.com", "linkedin.com", "wikipedia.org"]
FAKES = ["0nlinesbi.com", "paypa1-login.com", "paypal.com.secure-update.net", "sbi-secure-login.xyz",
         "hdfcbank-verify.top", "secure-hdfcbank-verify.xyz", "googel.com", "amazon-india-login.top",
         "metamaskloginiiu.webflow.io"]
URL = ["url_len", "path_len", "query_len", "n_segments", "n_params", "path_digit_ratio", "path_entropy",
       "n_path_words", "has_script_ext", "has_at", "n_percent", "has_ip_host", "has_port",
       "double_slash_in_path", "longest_segment", "is_home"]

TLDS = ["com", "net", "org", "in", "co.in", "xyz", "top", "online", "site", "info", "cfd", "shop", "club"]
WORDS = ["login", "secure", "verify", "account", "update", "support", "wallet",
         "online", "alert", "service", "help", "official"]
SWAP = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}
PATHS = ["", "", "/login", "/login.php", "/verify/account", "/secure/update", "/signin/confirm.php",
         "/wp-content/auth/index.html", "/account/recover?id="]


def reg(host):
    r = extractor(host)
    return getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain or host


def get_host(url):
    try:
        u = str(url).strip()
        return (urlsplit(u if "://" in u else "http://" + u).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def is_held(text):
    return zlib.crc32(text.encode()) % 5 == 0


def address_text(url):
    u = str(url).strip().lower()
    for prefix in ("https://", "http://"):
        if u.startswith(prefix):
            u = u[len(prefix):]
            break
    if u.startswith("www."):
        u = u[4:]
    return u[:300]


def make_lookalikes(brand_list, n, seed):
    rng = random.Random(seed)
    out = set()
    while len(out) < n:
        b = rng.choice(brand_list)
        kind = rng.randrange(6)
        tld, w, w2 = rng.choice(TLDS), rng.choice(WORDS), rng.choice(WORDS)
        if kind == 0:
            spots = [i for i, c in enumerate(b) if c in SWAP]
            if not spots:
                continue
            i = rng.choice(spots)
            host = b[:i] + SWAP[b[i]] + b[i + 1:] + "." + tld
        elif kind == 1:
            if len(b) < 5:
                continue
            i = rng.randrange(1, len(b) - 1)
            t = rng.randrange(3)
            if t == 0:
                name = b[:i] + b[i + 1:]
            elif t == 1:
                name = b[:i] + b[i] + b[i:]
            else:
                name = b[:i] + b[i + 1] + b[i] + b[i + 2:]
            if name == b:
                continue
            host = name + "." + tld
        elif kind == 2:
            host = b + "-" + w + "." + tld
        elif kind == 3:
            host = w + "-" + b + "." + tld
        elif kind == 4:
            host = b + "." + w + "-" + w2 + "." + tld
        else:
            host = b + ".com." + w + "-" + w2 + "." + tld
        out.add(host)
    return sorted(out)


def with_paths(hosts, seed):
    rng = random.Random(seed)
    urls = []
    for h in hosts:
        p = rng.choice(PATHS)
        if p.endswith("="):
            p += str(rng.randrange(10 ** 6, 10 ** 9))
        urls.append("https://" + h + p)
    return urls
import random
import string

ALPHA = string.ascii_letters + string.digits + "-_"
HEX = "0123456789abcdef"
SLUGS = ["notes", "report", "share", "project", "invoice", "photos", "guide", "plan"]
# (host prefix, path pattern): the pieces in braces are filled with random text
STYLES = [
    ("docs.", "/document/d/{a44}/edit"),
    ("docs.", "/spreadsheets/d/{a44}/edit"),
    ("drive.", "/file/d/{a33}/view"),
    ("drive.", "/drive/folders/{a33}"),
    ("", "/d/{a28}/edit"),
    ("", "/{h32}"),
    ("", "/p/{a11}"),
    ("", "/watch/{a11}"),
    ("", "/s/{h24}/{slug}"),
    ("app.", "/board/{h32}"),
]


def _fill(rng, pattern):
    out = pattern
    for key, n in (("{a44}", 44), ("{a33}", 33), ("{a28}", 28), ("{a11}", 11)):
        out = out.replace(key, "".join(rng.choice(ALPHA) for _ in range(n)))
    for key, n in (("{h32}", 32), ("{h24}", 24)):
        out = out.replace(key, "".join(rng.choice(HEX) for _ in range(n)))
    return out.replace("{slug}", rng.choice(SLUGS))


def make_id_urls(domains, seed):
    # Legitimate-style addresses whose path has a long random ID.
    rng = random.Random(seed)
    hosts, urls = [], []
    for d in domains:
        prefix, pattern = rng.choice(STYLES)
        host = prefix + d
        hosts.append(host)
        urls.append("https://" + host + _fill(rng, pattern))
    return hosts, urls
import random

from src.common import *  # noqa: F401,F403
from src.common import PATHS, SWAP, TLDS, WORDS
from src.features import EXTRA_BRANDS

# keys next to each letter on a keyboard
KEYS = {
    "a": "qsz", "b": "vgn", "c": "xdv", "d": "sfe", "e": "wrd", "f": "dgr",
    "g": "fht", "h": "gjy", "i": "uok", "j": "hku", "k": "jli", "l": "kop",
    "m": "nj", "n": "bhm", "o": "ipl", "p": "ol", "q": "wa", "r": "etf",
    "s": "adw", "t": "ryg", "u": "yij", "v": "cfb", "w": "qes", "x": "zsc",
    "y": "tuh", "z": "xas",
}
# endings used for "known name with another ending" (real sites often use in, net, org)
CHEAP_ENDINGS = ["xyz", "top", "online", "site", "info", "cfd", "shop", "club"]
KINDS = ["digit_swap", "missing", "doubled", "swapped", "neighbour", "ending",
         "brand_word", "word_brand", "brand_dots", "brand_com_dots"]
WEIGHTS = [1, 1, 1, 1, 1.5, 1.5, 1, 1, 0.7, 0.7]
# kinds that only use the most popular names
FAMOUS_KINDS = {"digit_swap", "missing", "doubled", "swapped", "neighbour", "ending"}


def pick_tld(rng):
    # half of the typo addresses end in .com, the rest use a random ending
    return "com" if rng.random() < 0.5 else rng.choice(TLDS)


def make_lookalikes(brand_list, n, seed, famous_share=0.3):
    rng = random.Random(seed)
    known = set(brand_list)
    extra = set(EXTRA_BRANDS)
    cut = int(len(brand_list) * famous_share)
    famous = [b for i, b in enumerate(brand_list) if i < cut or b in extra]
    out = set()
    while len(out) < n:
        kind = rng.choices(KINDS, WEIGHTS)[0]
        b = rng.choice(famous if kind in FAMOUS_KINDS else brand_list)
        w, w2 = rng.choice(WORDS), rng.choice(WORDS)
        if kind == "digit_swap":
            spots = [i for i, c in enumerate(b) if c in SWAP]
            if not spots:
                continue
            i = rng.choice(spots)
            host = b[:i] + SWAP[b[i]] + b[i + 1:] + "." + pick_tld(rng)
        elif kind in ("missing", "doubled", "swapped", "neighbour"):
            if len(b) < 5:
                continue
            i = rng.randrange(1, len(b) - 1)
            if kind == "missing":
                name = b[:i] + b[i + 1:]
            elif kind == "doubled":
                name = b[:i] + b[i] + b[i:]
            elif kind == "swapped":
                name = b[:i] + b[i + 1] + b[i] + b[i + 2:]
            else:
                if b[i] not in KEYS:
                    continue
                name = b[:i] + rng.choice(KEYS[b[i]]) + b[i + 1:]
            if name == b or name in known:
                continue
            host = name + "." + pick_tld(rng)
        elif kind == "ending":
            host = b + "." + rng.choice(CHEAP_ENDINGS)
        elif kind == "brand_word":
            host = b + "-" + w + "." + rng.choice(TLDS)
        elif kind == "word_brand":
            host = w + "-" + b + "." + rng.choice(TLDS)
        elif kind == "brand_dots":
            host = b + "." + w + "-" + w2 + "." + rng.choice(TLDS)
        else:
            host = b + ".com." + w + "-" + w2 + "." + rng.choice(TLDS)
        out.add(host)
    return sorted(out)


def with_paths(hosts, seed, bare_share=0.7):
    # most addresses stay bare; the rest get a phishing-style path
    rng = random.Random(seed)
    paths = [p for p in PATHS if p]
    urls = []
    for h in hosts:
        p = "" if rng.random() < bare_share else rng.choice(paths)
        if p.endswith("="):
            p += str(rng.randrange(10 ** 6, 10 ** 9))
        urls.append("https://" + h + p)
    return urls
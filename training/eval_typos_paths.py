import random

import pandas as pd

from src import predict

random.seed(5)
KEYS = {
    "a": "qsz", "b": "vgn", "c": "xdv", "d": "sfe", "e": "wrd", "f": "dgr",
    "g": "fht", "h": "gjy", "i": "uok", "j": "hku", "k": "jli", "l": "kop",
    "m": "nj", "n": "bhm", "o": "ipl", "p": "ol", "q": "wa", "r": "etf",
    "s": "adw", "t": "ryg", "u": "yij", "v": "cfb", "w": "qes", "x": "zsc",
    "y": "tuh", "z": "xas",
}

tr = pd.read_csv("data/tranco.csv", header=None, names=["rank", "domain"], nrows=2000).dropna()
tr = tr[tr["domain"].str.endswith(".com")]
names = [d[:-4] for d in tr["domain"] if "." not in d[:-4] and d[:-4].isalpha() and 5 <= len(d[:-4]) <= 12]
names = names[:300]


def swapped(n):
    i = random.randrange(len(n) - 1)
    return n[:i] + n[i + 1] + n[i] + n[i + 2:] + ".com"


def wrong_key(n):
    i = random.randrange(len(n))
    return n[:i] + random.choice(KEYS[n[i]]) + n[i + 1:] + ".com"


def other_ending(n):
    return n + random.choice([".xyz", ".top", ".info", ".online"])


kinds = {"two letters swapped": swapped, "neighbour key": wrong_key, "other ending": other_ending}
paths = ["", "/login", "/verify/account"]

print("Synthetic typo addresses, model only. Phishing caught at the strict cut-off")
print(f"Strict cut-off: {predict.STRICT_THRESHOLD:.3f}")
print()
print(f"{'kind':<22}" + "".join(f"{('path ' + p) if p else 'no path':>20}" for p in paths))
for kind, make in kinds.items():
    hosts = [make(n) for n in names]
    line = f"{kind:<22}"
    for p in paths:
        scores = [predict.phishing_probability("https://" + h + p, h)[0] for h in hosts]
        caught = sum(s >= predict.STRICT_THRESHOLD for s in scores) / len(scores) * 100
        line += f"{caught:>19.1f}%"
    print(line)
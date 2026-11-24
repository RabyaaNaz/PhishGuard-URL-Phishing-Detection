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
print("Brand names used:", len(names), "(from the Tranco top list)")


def missing(n):
    i = random.randrange(len(n))
    return n[:i] + n[i + 1:] + ".com"


def swapped(n):
    i = random.randrange(len(n) - 1)
    return n[:i] + n[i + 1] + n[i] + n[i + 2:] + ".com"


def doubled(n):
    i = random.randrange(len(n))
    return n[:i] + n[i] + n[i:] + ".com"


def wrong_key(n):
    i = random.randrange(len(n))
    return n[:i] + random.choice(KEYS[n[i]]) + n[i + 1:] + ".com"


def other_ending(n):
    return n + random.choice([".xyz", ".top", ".info", ".online"])


kinds = {
    "letter missing": missing,
    "two letters swapped": swapped,
    "letter doubled": doubled,
    "neighbour key": wrong_key,
    "other ending": other_ending,
}

rows = []
for kind, make in kinds.items():
    for n in names:
        host = make(n)
        prob, _ = predict.phishing_probability("https://" + host, host)
        rows.append({"kind": kind, "host": host, "score": prob})
df = pd.DataFrame(rows)

print("Synthetic typo addresses of famous brands, model only")
print(f"Cut-offs: normal {predict.THRESHOLD:.3f} | strict {predict.STRICT_THRESHOLD:.3f}")
print()
for kind in kinds:
    part = df[df["kind"] == kind]
    normal = (part["score"] >= predict.THRESHOLD).mean() * 100
    strict = (part["score"] >= predict.STRICT_THRESHOLD).mean() * 100
    print(f"{kind:<22} caught normal {normal:5.1f}% | strict {strict:5.1f}%")
print()
allnormal = (df["score"] >= predict.THRESHOLD).mean() * 100
allstrict = (df["score"] >= predict.STRICT_THRESHOLD).mean() * 100
print(f"All kinds together     caught normal {allnormal:5.1f}% | strict {allstrict:5.1f}%")
print()
print("Some missed examples (strict cut-off):")
missed = df[df["score"] < predict.STRICT_THRESHOLD].sample(15, random_state=1)
for _, r in missed.iterrows():
    print(f"  {r['host']:<30} {r['score'] * 100:5.1f}%")
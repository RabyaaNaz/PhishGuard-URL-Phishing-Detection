import random

import joblib
import pandas as pd

from src.brand_features import brand_features
from src.common import address_text, get_host
from src.features import lexical_features, load_brands
from src.url_features import url_features

BRANDS = load_brands()
MODELS = {
    "old": joblib.load("models/final_model_FROZEN_stacked.joblib"),
    "v2": joblib.load("models/final_model.joblib"),
    "v3": joblib.load("models/final_model_candidate_v3.joblib"),
}


def clean(url):
    return str(url).split("#")[0].split("?")[0]


def score(pkg, urls):
    urls = [clean(u) for u in urls]
    hosts = [get_host(u) for u in urls]
    hosts = [h[4:] if h.startswith("www.") else h for h in hosts]
    f = lexical_features(hosts, BRANDS).add_prefix("n_").reset_index(drop=True)
    u = pd.DataFrame([url_features(x) for x in urls])
    row = pd.concat([f, u, brand_features(hosts, set(pkg["brand_tokens"]))], axis=1)
    row["name_score"] = pkg["name_model"].predict_proba(hosts)[:, 1]
    row = row[pkg["features"]]
    text_score = pkg["text_model"].predict_proba([address_text(x) for x in urls])[:, 1]
    return pkg["model"].predict_proba(row.assign(text_score=text_score))[:, 1]


phish = pd.read_csv("data/fresh/phishing_fresh.csv")["url"].astype(str).tolist()
legit = pd.read_csv("data/fresh/legit_fresh.csv")["url"].astype(str).tolist()
print(f"Fresh phishing: {len(phish)} | fresh legitimate: {len(legit)} (model only)")
print()
fresh = {}
for name, pkg in MODELS.items():
    sp, sl = score(pkg, phish), score(pkg, legit)
    fresh[name] = {}
    for label, key in [("normal", "threshold_95"), ("strict", "threshold_98")]:
        cut = pkg[key]
        caught = (sp >= cut).mean() * 100
        false = (sl >= cut).mean() * 100
        fresh[name][label] = (caught, false)
        print(f"{name:<4} {label:<7} cut {cut:.3f} | phishing caught {caught:5.1f}% | false alarms {false:5.1f}%")
print()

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
names = [d[:-4] for d in tr["domain"] if "." not in d[:-4] and d[:-4].isalpha() and 5 <= len(d[:-4]) <= 12][:300]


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


kinds = {"letter missing": missing, "two letters swapped": swapped, "letter doubled": doubled,
         "neighbour key": wrong_key, "other ending": other_ending}
print("Synthetic bare typos of famous names, caught at each model's STRICT cut-off")
allhosts = []
per_kind = {}
for kind, make in kinds.items():
    hosts = [make(n) for n in names]
    allhosts += hosts
    line = f"{kind:<22}"
    for name, pkg in MODELS.items():
        s = score(pkg, ["https://" + h for h in hosts])
        line += f" {name} {(s >= pkg['threshold_98']).mean() * 100:5.1f}% |"
    print(line)
line = f"{'all kinds':<22}"
typo_all = {}
for name, pkg in MODELS.items():
    s = score(pkg, ["https://" + h for h in allhosts])
    typo_all[name] = (s >= pkg["threshold_98"]).mean() * 100
    line += f" {name} {typo_all[name]:5.1f}% |"
print(line)
print()

checks = [
    "https://docs.google.com/document/d/1mCn2XmWPNY96oUEE8pwU-VbikCx1-RSm54q_pV3OwOI/edit?pli=1&tab=t.i2wqxc47x202",
    "https://docs.google.com/document/d/1H9qL55_iIgYIPlfTy9rNto-DSeJ3aSncV7nqyKXyAoA/edit?tab=t.qvitycu7kamw#heading=h.to7f9qja2085",
    "https://www.savana.com/?srsltid=AYCX9vL-0rEWz2RH7NukXL9Q4gCOzjeRIc-sexcOlvAaFcUSbWZx-6T0",
    "https://www.gatevidyalay.com/tag/theory-of-computation-tutorial/",
    "https://gateoverflow.in/51280/finite-state-machine",
    "https://cstaleem.com/non-deterministic-finite-automata-nfa",
    "https://docs-cybersec.thalesgroup.com/bundle/on-premises-knowledgebase-reference-guide/page/abnormally_long_url.htm",
    "https://bankofbaroda.bank.in/", "https://onlinesbi.com", "https://sbi.co.in", "https://irctc.co.in",
    "https://smkvbastar.ac.in", "https://amzon.com", "https://googel.com", "https://www.goolge.com",
    "https://en.wikipedia.xyz", "https://0nlinesbi.com", "https://paypa1-login.com",
]
print("Phishing score % per model (* = at or above that model's strict cut-off)")
print(f"{'address':<58}" + "".join(f"{n:>10}" for n in MODELS))
all_scores = {n: score(p, checks) for n, p in MODELS.items()}
for i, u in enumerate(checks):
    line = f"{u.replace('https://', '')[:56]:<58}"
    for n, p in MODELS.items():
        v = all_scores[n][i]
        line += f"{v * 100:>8.1f}{'*' if v >= p['threshold_98'] else ' '} "
    print(line)
print()

v3 = MODELS["v3"]
docs_pass = all(all_scores["v3"][i] < v3["threshold_98"] for i in (0, 1))
caught, false = fresh["v3"]["strict"]
print("Rules for promoting v3 (strict cut-off):")
print("  1. both Google Docs pages pass:           ", "PASS" if docs_pass else "FAIL")
print(f"  2. bare typos caught >= 75%:  {typo_all['v3']:.1f}%  ", "PASS" if typo_all["v3"] >= 75 else "FAIL")
print(f"  3. fresh false alarms <= 4.7%: {false:.1f}%  ", "PASS" if false <= 4.7 else "FAIL")
print(f"  4. fresh phishing caught >= 75%: {caught:.1f}%  ", "PASS" if caught >= 75 else "FAIL")
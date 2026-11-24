import random

import joblib
import pandas as pd

from src.brand_features import brand_features
from src.common import address_text, get_host
from src.features import lexical_features, load_brands
from src.url_features import url_features

pkg = joblib.load("models/candidates_v2.joblib")
FEATURES = pkg["features"]
TOKENS = set(pkg["brand_tokens"])
BRANDS = load_brands()
STACK = "3 Stacked (adds full-address text model)"
TUNED = "2 Boosting (tuned)"
CUTS = {"stacked": pkg["cuts"][STACK], "tuned": pkg["cuts"][TUNED]}


def clean(url):
    return str(url).split("#")[0].split("?")[0]


def build(urls):
    urls = [clean(u) for u in urls]
    hosts = [get_host(u) for u in urls]
    hosts = [h[4:] if h.startswith("www.") else h for h in hosts]
    f = lexical_features(hosts, BRANDS).add_prefix("n_").reset_index(drop=True)
    u = pd.DataFrame([url_features(x) for x in urls])
    parts = [f, u, brand_features(hosts, TOKENS)]
    row = pd.concat(parts, axis=1)
    row["name_score"] = pkg["name_model"].predict_proba(hosts)[:, 1]
    row = row[FEATURES]
    texts = [address_text(x) for x in urls]
    return row, texts


def scores(urls):
    row, texts = build(urls)
    stacked = pkg["stack_gb"].predict_proba(
        row.assign(text_score=pkg["text_model"].predict_proba(texts)[:, 1]))[:, 1]
    tuned = pkg["gb_best"].predict_proba(row)[:, 1]
    return {"stacked": stacked, "tuned": tuned}


phish = pd.read_csv("data/fresh/phishing_fresh.csv")["url"].astype(str).tolist()
legit = pd.read_csv("data/fresh/legit_fresh.csv")["url"].astype(str).tolist()
sp, sl = scores(phish), scores(legit)

print(f"Fresh phishing: {len(phish)} | fresh legitimate: {len(legit)} (model only)")
print("Old model for comparison: strict caught 81.7%, false alarms 3.7% | normal caught 92.3%, false alarms 9.3%")
print()
for name in ["stacked", "tuned"]:
    for label, i in [("normal", 0), ("strict", 1)]:
        cut = CUTS[name][i]
        caught = (sp[name] >= cut).mean() * 100
        false = (sl[name] >= cut).mean() * 100
        print(f"{name:<8} {label:<7} cut {cut:.3f} | phishing caught {caught:5.1f}% | false alarms {false:5.1f}%")
print()

# synthetic bare typos of famous names, same addresses as the earlier typo test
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
print("Synthetic bare typos of famous names (old model strict: 45.7 / 6.0 / 70.3 / 5.3 / 11.0, all 27.7)")
allhosts = []
for kind, make in kinds.items():
    hosts = [make(n) for n in names]
    allhosts += hosts
    s = scores(["https://" + h for h in hosts])
    line = f"{kind:<22}"
    for name in ["stacked", "tuned"]:
        line += f" {name} strict {(s[name] >= CUTS[name][1]).mean() * 100:5.1f}% |"
    print(line)
s = scores(["https://" + h for h in allhosts])
print(f"{'all kinds':<22}" + "".join(
    f" {n} strict {(s[n] >= CUTS[n][1]).mean() * 100:5.1f}% |" for n in ["stacked", "tuned"]))
print()

named = ["onlinesbi.com", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com", "paytm.com",
         "irctc.co.in", "uidai.gov.in", "incometax.gov.in", "flipkart.com", "amazon.in", "github.com",
         "instagram.com", "whatsapp.com", "netflix.com", "paypal.com", "microsoft.com", "dropbox.com",
         "linkedin.com", "wikipedia.org", "bankofbaroda.bank.in", "smkvbastar.ac.in"]
hand = ["amzon.com", "googel.com", "en.wikipedia.xyz", "0nlinesbi.com", "paypa1-login.com",
        "paypal.com.secure-update.net"]
urls = ["https://" + d for d in named + hand] + [
    "https://www.savana.com/?srsltid=AYCX9vL-0rEWz2RH7NukXL9Q4gCOzjeRIc-sexcOlvAaFcUSbWZx-6T0",
    "https://docs-cybersec.thalesgroup.com/bundle/on-premises-knowledgebase-reference-guide/page/abnormally_long_url.htm",
    "https://cstaleem.com/non-deterministic-finite-automata-nfa",
]
s = scores(urls)
print("Named real sites, then hand-tried examples (phishing score %, stacked | tuned). Strict cut-offs:",
      round(CUTS["stacked"][1], 3), "|", round(CUTS["tuned"][1], 3))
for i, u in enumerate(urls):
    print(f"  {u.replace('https://', '')[:60]:<62} {s['stacked'][i] * 100:5.1f} | {s['tuned'][i] * 100:5.1f}")
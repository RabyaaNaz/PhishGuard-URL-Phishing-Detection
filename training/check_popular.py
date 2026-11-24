import warnings

import joblib
import pandas as pd

from src.predict import THRESHOLD, phishing_probability

warnings.filterwarnings("ignore")
T_STRICT = float(joblib.load("models/final_model.joblib")["threshold_98"])

NAMED = ["onlinesbi.com", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com",
         "paytm.com", "irctc.co.in", "uidai.gov.in", "incometax.gov.in", "flipkart.com",
         "amazon.in", "github.com", "instagram.com", "whatsapp.com", "netflix.com",
         "paypal.com", "microsoft.com", "dropbox.com", "linkedin.com", "wikipedia.org"]

allow = set(open("models/allowlist.txt", encoding="utf-8").read().split())
tr = pd.read_csv("data/tranco.csv", header=None, names=["rank", "domain"], nrows=100000).dropna()
tr = tr[~tr["domain"].isin(allow)]
pool_a = tr[(tr["rank"] > 5000) & (tr["rank"] <= 20000)].sample(1000, random_state=3)
pool_b = tr[tr["rank"] > 20000].sample(500, random_state=3)


def score(domain):
    return phishing_probability("https://" + domain, domain)[0]


print("Cut-offs: normal =", round(THRESHOLD, 3), "| strict =", round(T_STRICT, 3))
print()
print("=== Named real sites (phishing score %) ===")
for d in NAMED:
    print("  ", d.ljust(22), round(score(d) * 100, 1))

for name, pool in [("ranks 5,001-20,000", pool_a), ("ranks 20,001-100,000", pool_b)]:
    scores = pool["domain"].map(score)
    print()
    print("=== Real popular domains,", name, "(", len(pool), "domains ) ===")
    print("flagged at the normal cut-off:", round((scores >= THRESHOLD).mean() * 100, 1), "%")
    print("flagged at the strict cut-off:", round((scores >= T_STRICT).mean() * 100, 1), "%")
    worst = pool.assign(score=(scores * 100).round(1)).sort_values("score", ascending=False).head(12)
    print("highest scores:")
    print(worst[["domain", "score"]].to_string(index=False))
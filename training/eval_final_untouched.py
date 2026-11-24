import math
from urllib.parse import urlparse

import pandas as pd

from src import predict

PHISH_START = 1954
LEGIT_START = 1565


def get_host(url):
    if "//" not in url:
        url = "http://" + url
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def score_urls(urls):
    out = []
    for url in urls:
        try:
            prob, _ = predict.phishing_probability(url, get_host(url))
        except Exception:
            prob = None
        out.append(prob)
    return pd.Series(out, index=urls.index)


def wilson(k, n):
    # 95% confidence range for a share k out of n
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half) * 100, (centre + half) * 100


phish_all = pd.read_csv("data/fresh/phishing_fresh.csv")
legit_all = pd.read_csv("data/fresh/legit_fresh.csv")
phish = phish_all.iloc[PHISH_START:].copy()
legit = legit_all.iloc[LEGIT_START:].copy()
print("Final evaluation on untouched rows only (model only: no allowlist, no Google Safe Browsing)")
print(f"New phishing rows: {len(phish)} | new legitimate rows: {len(legit)}")
if len(phish):
    print("Phishing first seen from", phish["first_seen"].min(), "to", phish["first_seen"].max())
if len(phish) < 300:
    print("Warning: fewer than 300 new phishing rows; the phishing number will be uncertain.")
print()

phish["score"] = score_urls(phish["url"].astype(str))
legit["score"] = score_urls(legit["url"].astype(str))
phish = phish.dropna(subset=["score"])
legit = legit.dropna(subset=["score"])
print(f"Scored: {len(phish)} phishing, {len(legit)} legitimate")
print()

for name, cut in [("STRICT (used by website and extension)", predict.STRICT_THRESHOLD),
                  ("NORMAL", predict.THRESHOLD)]:
    caught = int((phish["score"] >= cut).sum())
    missed = len(phish) - caught
    flagged = int((legit["score"] >= cut).sum())
    passed = len(legit) - flagged
    lo1, hi1 = wilson(caught, len(phish))
    lo2, hi2 = wilson(flagged, len(legit))
    print(f"--- {name}, cut-off {cut:.3f} ---")
    print(f"Phishing caught: {caught} of {len(phish)} = {caught / len(phish) * 100:.1f}% (95% range {lo1:.1f}% to {hi1:.1f}%)")
    print(f"Real sites passed: {passed} of {len(legit)} = {passed / len(legit) * 100:.1f}%")
    print(f"False alarm rate: {flagged / len(legit) * 100:.1f}% (95% range {lo2:.1f}% to {hi2:.1f}%)")
    print("Confusion matrix (rows = truth, columns = model said):")
    print("                 said legit   said phishing")
    print(f"  real site      {passed:>10}   {flagged:>13}")
    print(f"  phishing       {missed:>10}   {caught:>13}")
    print()

flag = legit["score"] >= predict.STRICT_THRESHOLD
print("False alarms by kind of page (strict cut-off, %):")
print((flag.groupby(legit["kind"]).mean() * 100).round(1).to_string())
print()
print("False alarms by site rank (strict cut-off, %):")
group = pd.cut(legit["rank"], [0, 5000, 20000, 100000], labels=["top 5000", "5001-20000", "20001-100000"])
print((flag.groupby(group, observed=True).mean() * 100).round(1).to_string())

legit.to_csv("data/fresh/final_untouched_legit_scored.csv", index=False)
phish.to_csv("data/fresh/final_untouched_phishing_scored.csv", index=False)
print()
print("Saved scored files in data/fresh/ (final_untouched_*.csv)")
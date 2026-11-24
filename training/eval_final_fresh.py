from urllib.parse import urlparse

import pandas as pd

from src import predict


def get_host(url):
    if "//" not in url:
        url = "http://" + url
    return (urlparse(url).hostname or "").lower()


def score_urls(urls):
    scores = []
    for url in urls:
        host = get_host(url)
        try:
            prob, _ = predict.phishing_probability(url, host)
        except Exception:
            prob = None
        scores.append(prob)
    return pd.Series(scores, index=urls.index)


phish = pd.read_csv("data/fresh/phishing_fresh.csv")
legit = pd.read_csv("data/fresh/legit_fresh.csv")
phish["score"] = score_urls(phish["url"].astype(str))
legit["score"] = score_urls(legit["url"].astype(str))
phish = phish.dropna(subset=["score"])
legit = legit.dropna(subset=["score"])

print("Model only (no allowlist, no Google Safe Browsing)")
print(f"Fresh phishing URLs: {len(phish)} | fresh legitimate URLs: {len(legit)}")
print()

for name, cut in [("normal", predict.THRESHOLD), ("strict", predict.STRICT_THRESHOLD)]:
    caught = int((phish["score"] >= cut).sum())
    missed = len(phish) - caught
    flagged = int((legit["score"] >= cut).sum())
    passed = len(legit) - flagged
    print(f"--- {name} cut-off ({cut:.3f}) ---")
    print(f"Phishing caught: {caught} of {len(phish)} ({caught / len(phish) * 100:.1f}%)")
    print(f"Real sites passed: {passed} of {len(legit)} ({passed / len(legit) * 100:.1f}%)")
    print(f"False alarm rate: {flagged / len(legit) * 100:.1f}%")
    print("Confusion matrix (rows = truth, columns = model said):")
    print(f"                 said legit   said phishing")
    print(f"  real site      {passed:>10}   {flagged:>13}")
    print(f"  phishing       {missed:>10}   {caught:>13}")
    print()

print("False alarms by kind of page (strict cut-off):")
flag = legit["score"] >= predict.STRICT_THRESHOLD
print((flag.groupby(legit["kind"]).mean() * 100).round(1).to_string())
print()
print("False alarms by site rank (strict cut-off):")
group = pd.cut(legit["rank"], [0, 5000, 20000, 100000], labels=["top 5000", "5001-20000", "20001-100000"])
print((flag.groupby(group, observed=True).mean() * 100).round(1).to_string())

legit.to_csv("data/fresh/legit_scored.csv", index=False)
phish.to_csv("data/fresh/phishing_scored.csv", index=False)
print()
print("Saved scored files in data/fresh/")
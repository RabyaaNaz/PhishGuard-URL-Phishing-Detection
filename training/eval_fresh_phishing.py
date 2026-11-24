from urllib.parse import urlparse

import pandas as pd

from src import predict


def get_host(url):
    # Take the host name from the address. Add a scheme if it is missing.
    if "//" not in url:
        url = "http://" + url
    return (urlparse(url).hostname or "").lower()


def score_all(urls):
    scores = []
    skipped = 0
    for url in urls:
        host = get_host(url)
        if not host:
            skipped += 1
            continue
        try:
            prob, _ = predict.phishing_probability(url, host)
        except Exception:
            skipped += 1
            continue
        scores.append(prob)
    return pd.Series(scores), skipped


def report(label, scores, skipped):
    normal = (scores >= predict.THRESHOLD).mean() * 100
    strict = (scores >= predict.STRICT_THRESHOLD).mean() * 100
    print(f"{label}")
    print(f"  URLs scored: {len(scores)}   skipped: {skipped}")
    print(f"  phishing caught (normal cut-off): {normal:.1f}%")
    print(f"  phishing caught (strict cut-off): {strict:.1f}%")
    print()


data = pd.read_csv("data/fresh/phishing_fresh.csv")
urls = data["url"].astype(str).tolist()
with_extras = sum(("?" in u) or ("#" in u) for u in urls)
print(f"Fresh phishing URLs: {len(urls)} (with '?' or '#' part: {with_extras})")
print(f"Cut-offs: normal {predict.THRESHOLD:.3f} | strict {predict.STRICT_THRESHOLD:.3f}")
print()

# Run 1: with the new step that removes the part after '?' and '#'
new_scores, new_skipped = score_all(urls)
report("With extras removed (current predict.py)", new_scores, new_skipped)

# Run 2: same URLs, with the removal step switched off
predict.strip_extras = lambda u: u
old_scores, old_skipped = score_all(urls)
report("With full address (old behaviour)", old_scores, old_skipped)
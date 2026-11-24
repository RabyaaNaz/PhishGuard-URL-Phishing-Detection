import random
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from app import ALLOWLIST, model, model_host, parse_url
from src.analyze import analyze, gather

N_PHISH, N_POP, N_TAIL = 50, 15, 35
random.seed(7)

# ---- 1. phishing URLs from the OpenPhish community feed (one per hostname)
with open("data/openphish_feed.txt", encoding="utf-8", errors="ignore") as f:
    feed = [line.strip() for line in f if line.strip().startswith("http")]
random.shuffle(feed)

seen, phish = set(), []
for u in feed:
    try:
        _, h = parse_url(u)
    except ValueError:
        continue
    if h in seen:
        continue
    seen.add(h)
    phish.append(u)
    if len(phish) == N_PHISH:
        break

# ---- 2. legitimate sites from the Tranco list
tr = pd.read_csv("data/tranco.csv", header=None, names=["rank", "domain"])
pop = tr.iloc[:5000]["domain"].sample(N_POP, random_state=7).tolist()
tail = tr.iloc[5000:100000]["domain"].sample(N_TAIL, random_state=7).tolist()

items = [("phishing", u) for u in phish]
items += [("popular", "https://" + d) for d in pop]
items += [("tail", "https://" + d) for d in tail]
print("URLs to test:", len(items), "| phishing:", len(phish), "| popular:", len(pop), "| tail:", len(tail))

# ---- 3. name-pattern model scores (done one by one, in the main thread)
prepared = []
for group, url in items:
    try:
        full, raw_host = parse_url(url)
    except ValueError:
        continue
    host = model_host(raw_host)
    score = float(model.predict_proba([host])[0][list(model.classes_).index(1)])
    prepared.append((group, full, raw_host, host, score))

# ---- 4. network evidence for all URLs (a few at a time)
print("Checking evidence over the network. This takes a few minutes...")
with ThreadPoolExecutor(max_workers=4) as pool:
    evidence = list(pool.map(lambda p: gather(p[1], p[2]), prepared))


def old_verdict(score, in_allow):
    if in_allow:
        return "legit"
    if score >= 0.65:
        return "phishing"
    if score >= 0.30:
        return "suspicious"
    return "legit"


def new_verdict(label):
    if label in ("Likely Phishing", "Reported as Unsafe"):
        return "phishing"
    if label.startswith("Suspicious"):
        return "suspicious"
    if label.startswith("Cannot Verify"):
        return "unverifiable"
    return "legit"


rows = []
for (group, full, raw_host, host, score), (sb, facts) in zip(prepared, evidence):
    in_allow = host in ALLOWLIST
    no_sb = {"status": "error", "detail": "disabled for test"}
    res_b = analyze(score, in_allow, no_sb, facts)
    res_c = analyze(score, in_allow, sb, facts)
    rows.append({
        "group": group,
        "url": full,
        "name_score": round(score, 3),
        "in_allowlist": in_allow,
        "safe_browsing": sb.get("status"),
        "resolves": (facts or {}).get("resolves"),
        "age_days": (facts or {}).get("domain_age_days"),
        "A_old_site": old_verdict(score, in_allow),
        "B_no_google": new_verdict(res_b["label"]),
        "C_full": new_verdict(res_c["label"]),
        "C_label": res_c["label"],
    })

df = pd.DataFrame(rows)
df.to_csv("docs/system_test_results.csv", index=False)

for col, name in [("A_old_site", "A: old website (name model + allowlist)"),
                  ("B_no_google", "B: new system without Google Safe Browsing"),
                  ("C_full", "C: full new system")]:
    print()
    print("=====", name, "=====")
    print(pd.crosstab(df["group"], df[col]))

print()
print("=== Phishing URLs the full system passed as legitimate ===")
print(df[(df["group"] == "phishing") & (df["C_full"] == "legit")][["url", "name_score", "safe_browsing"]].to_string(index=False))
print()
print("=== Legitimate sites the full system flagged as phishing or suspicious ===")
bad = df[(df["group"] != "phishing") & (df["C_full"].isin(["phishing", "suspicious"]))]
print(bad[["group", "url", "name_score", "C_label"]].to_string(index=False))
print()
print("Saved docs/system_test_results.csv")
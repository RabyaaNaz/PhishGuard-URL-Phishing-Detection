import os
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import pandas as pd
import tldextract

from src.domain_facts import domain_age_days, resolve, ssl_info
from src.features import lexical_features, load_brands
from src.url_features import url_features

extractor = tldextract.TLDExtract(suffix_list_urls=())
CACHE = "data/own/network_cache.csv"
OUT = "data/own/own_features.csv"
MAX_PER_DOMAIN = 15


def reg(host):
    r = extractor(host)
    return getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain or host


def raw_host(url):
    try:
        return (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def clean_host(h):
    return h[4:] if h.startswith("www.") else h


# Load the collected URLs
phish = pd.read_csv("data/own/phishing_collected.csv")
legit = pd.read_csv("data/own/legit_collected.csv")
a = pd.DataFrame({"url": phish["url"], "label": 1, "source": phish["source"], "first_seen": phish["first_seen"]})
b = pd.DataFrame({"url": legit["url"], "label": 0, "source": "tranco_links", "first_seen": "legit_batch"})
df = pd.concat([a, b], ignore_index=True).dropna(subset=["url"]).drop_duplicates("url")
df["raw_host"] = df["url"].map(raw_host)
df = df[df["raw_host"] != ""].copy()
df["hostname"] = df["raw_host"].map(clean_host)
df["reg"] = df["hostname"].map(reg)

# Remove URLs that appear with both labels, then cap URLs per registered domain
both = df.groupby("url")["label"].nunique()
df = df[~df["url"].isin(both[both > 1].index)]
df = df.sample(frac=1, random_state=1).groupby(["label", "reg"]).head(MAX_PER_DOMAIN).reset_index(drop=True)
print("URLs after cleaning and per-domain cap:", len(df),
      "| phishing:", int((df.label == 1).sum()), "| legitimate:", int((df.label == 0).sum()))

# Network facts: one lookup per host, saved in a cache so reruns continue where they stopped
cache = {}
if os.path.exists(CACHE):
    for r in pd.read_csv(CACHE).to_dict("records"):
        cache[r["raw_host"]] = r
age_cache = {}


def net(host):
    row = {"raw_host": host, "resolves": 0, "ssl_status": "none", "ssl_issuer": "",
           "ssl_days_issued": -1, "ssl_days_expiry": -1, "age_days": -1}
    try:
        use = host
        ips = resolve(use)
        if not ips and not host.startswith("www."):
            use = "www." + host
            ips = resolve(use)
        if not ips:
            return row
        row["resolves"] = 1
        s = ssl_info(use, ips)
        row["ssl_status"] = s.get("status", "none")
        row["ssl_issuer"] = s.get("issuer", "") or ""
        row["ssl_days_issued"] = s.get("days_since_issued", -1)
        row["ssl_days_expiry"] = s.get("days_until_expiry", -1)
        dom = reg(host)
        if dom not in age_cache:
            ag = domain_age_days(host)
            age_cache[dom] = -1 if ag is None else ag
        row["age_days"] = age_cache[dom]
    except Exception:
        pass
    return row


todo = [h for h in df["raw_host"].unique() if h not in cache]
print("Hosts to check over the network:", len(todo), "(this can take 30-90 minutes; keep the window open)")
done = 0
with ThreadPoolExecutor(max_workers=24) as pool:
    for res in pool.map(net, todo):
        cache[res["raw_host"]] = res
        done += 1
        if done % 250 == 0:
            print("  checked", done, "of", len(todo))
            pd.DataFrame(list(cache.values())).to_csv(CACHE, index=False)
pd.DataFrame(list(cache.values())).to_csv(CACHE, index=False)

df = df.merge(pd.DataFrame(list(cache.values())), on="raw_host", how="left")
df["resolves"] = df["resolves"].fillna(0).astype(int)

# Feature columns (all rows are kept; the 'resolves' column is only used to select rows)
print("Computing name and URL features...")
brands = load_brands()
name_f = lexical_features(df["hostname"], brands).add_prefix("n_").reset_index(drop=True)
url_f = pd.DataFrame([url_features(u) for u in df["url"]])
df = pd.concat([df.reset_index(drop=True), name_f, url_f], axis=1)
df.to_csv(OUT, index=False)

print()
print("Rows kept:", len(df))
print(df.groupby(["label", "source"]).size().to_string())
print()
print("Share of URLs whose domain still resolves (percent):")
print((df.groupby("label")["resolves"].mean() * 100).round(1).to_string())
print()
print("Share with a path (percent):")
print(((1 - df.groupby("label")["is_home"].mean()) * 100).round(1).to_string())
print("Saved", OUT)
import re
import pandas as pd
import tldextract
from urllib.parse import urlparse

extractor = tldextract.TLDExtract(suffix_list_urls=())


def registered(host):
    r = extractor(host)
    dom = getattr(r, "top_domain_under_public_suffix", None)
    if dom is None:
        dom = r.registered_domain
    return dom or host


def normalize(u):
    u = str(u).strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def get_host(norm):
    try:
        return urlparse("http://" + norm).hostname or ""
    except ValueError:
        return ""


def has_path(norm):
    try:
        p = urlparse("http://" + norm)
        return int(p.path not in ("", "/") or bool(p.query))
    except ValueError:
        return 0


base = pd.read_csv("data/clean/urls_clean.csv")

phi = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
phi = phi.rename(columns={"URL": "url"})
phi["label"] = phi["label"].map({0: 1, 1: 0})   # flip: ours is 0 = legit, 1 = phishing
phi["source"] = "phiusiil"
phi["key"] = phi["url"].map(normalize)
phi = phi[phi["key"] != ""]
phi["hostname"] = phi["key"].map(get_host)
phi = phi[phi["hostname"] != ""]
phi["has_path"] = phi["key"].map(has_path)

df = pd.concat([base, phi[base.columns]], ignore_index=True)

n_labels = df.groupby("key")["label"].nunique()
df = df[~df["key"].isin(n_labels[n_labels > 1].index)]
df = df.drop_duplicates("key")

df["reg"] = df["hostname"].map(registered)

print("Rows:", len(df))
s = df.groupby(["source", "label"]).agg(rows=("key", "size"), pct_with_path=("has_path", "mean"))
s["pct_with_path"] = (s["pct_with_path"] * 100).round(1)
print(s)

df.to_csv("data/clean/urls_clean_v2.csv", index=False)
print("Saved data/clean/urls_clean_v2.csv")
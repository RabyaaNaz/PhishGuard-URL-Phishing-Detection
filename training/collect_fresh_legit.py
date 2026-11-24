import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import pandas as pd
import requests
import tldextract

from src.domain_facts import is_public, resolve

extractor = tldextract.TLDExtract(suffix_list_urls=())
os.makedirs("data/fresh", exist_ok=True)
OUT = "data/fresh/legit_fresh.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (student research project)"}
SKIP = re.compile(r"\.(jpg|jpeg|png|gif|svg|ico|css|js|pdf|zip|exe|mp4|mp3|xml|json|woff2?)(\?|$)", re.I)
N_TOP, N_TAIL = 150, 450
random.seed(99)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def reg(host):
    r = extractor(host)
    return getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain or host


def fetch_page(url):
    # Download page text only; every step must resolve to a public address.
    for _ in range(4):
        host = urlsplit(url).hostname
        ips = resolve(host) if host else []
        if not ips or not all(is_public(ip) for ip in ips):
            return None, url
        r = requests.get(url, headers=HEADERS, timeout=6, allow_redirects=False, stream=True)
        if 300 <= r.status_code < 400 and r.headers.get("Location"):
            url = urljoin(url, r.headers["Location"])
            continue
        if r.status_code != 200 or "text/html" not in r.headers.get("Content-Type", ""):
            return None, url
        return r.raw.read(300000, decode_content=True).decode("utf-8", errors="ignore"), url
    return None, url


def internal_links(html, page_url, base_reg):
    p = Links()
    try:
        p.feed(html)
    except Exception:
        return set()
    found = set()
    for h in p.hrefs:
        u = urljoin(page_url, h.strip())
        s = urlsplit(u)
        if s.scheme not in ("http", "https") or not s.hostname or SKIP.search(u):
            continue
        if reg(s.hostname) != base_reg or s.path in ("", "/"):
            continue
        found.add(u.split("#")[0])
    return found


def work(item):
    rank, domain = item
    try:
        html, final = fetch_page("https://" + domain + "/")
        if not html:
            return []
        base_reg = reg(urlsplit(final).hostname or domain)
        links = internal_links(html, final, base_reg)
        rows = [{"url": final, "source_domain": domain, "rank": rank, "kind": "home"}]
        for u in random.sample(sorted(links), min(4, len(links))):
            rows.append({"url": u, "source_domain": domain, "rank": rank, "kind": "internal"})
        # pages with long paths, taken from one inner page
        if links:
            page = random.choice(sorted(links))
            html2, final2 = fetch_page(page)
            if html2:
                deeper = internal_links(html2, final2, base_reg) - links
                long_ones = sorted(deeper, key=lambda x: -len(urlsplit(x).path))[:20]
                for u in random.sample(long_ones, min(2, len(long_ones))):
                    rows.append({"url": u, "source_domain": domain, "rank": rank, "kind": "deep"})
        return rows
    except Exception:
        return []


cols = ["url", "source_domain", "rank", "kind"]
old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=cols)

# Sites and addresses already used for training are never used here.
train_legit = pd.read_csv("data/own/legit_collected.csv")
used_domains = set(train_legit["source_domain"]) | set(old["source_domain"])
used_regs = {reg(d) for d in used_domains}
used_urls = set(train_legit["url"]) | set(old["url"])

tr = pd.read_csv("data/tranco.csv", header=None, names=["rank", "domain"], nrows=100000).dropna()
tr = tr[~tr["domain"].isin(used_domains)]
tr = tr[~tr["domain"].map(reg).isin(used_regs)]
top = tr[tr["rank"] <= 5000].sample(N_TOP, random_state=99)
tail = tr[tr["rank"] > 5000].sample(N_TAIL, random_state=99)
items = list(pd.concat([top, tail]).itertuples(index=False, name=None))
print("Visiting", len(items), "new sites (about 10-15 minutes)...")

with ThreadPoolExecutor(max_workers=16) as pool:
    results = list(pool.map(work, items))

new = pd.DataFrame([r for res in results for r in res], columns=cols)
new = new[~new["url"].isin(used_urls)]
out = pd.concat([old, new], ignore_index=True).drop_duplicates("url")
out.to_csv(OUT, index=False)
print("Sites that answered:", sum(1 for res in results if res), "of", len(items))
print("New URLs this run:", len(new), "| total now:", len(out))
print(out["kind"].value_counts().to_string())
print("Saved", OUT)
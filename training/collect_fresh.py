import datetime
import os

import pandas as pd
import requests

OUT = "data/fresh/phishing_fresh.csv"
os.makedirs("data/fresh", exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (student research project)"}

train_urls = set(pd.read_csv("data/own/phishing_collected.csv")["url"])
old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["url", "first_seen"])
known = set(old["url"]) | train_urls

try:
    r = requests.get("https://openphish.com/feed.txt", timeout=30, headers=HEADERS)
    r.raise_for_status()
except requests.RequestException as exc:
    raise SystemExit("Could not download the feed: " + type(exc).__name__)

urls = [x.strip() for x in r.text.splitlines() if x.strip().startswith("http")]
new = [u for u in dict.fromkeys(urls) if u not in known]
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
out = pd.concat([old, pd.DataFrame({"url": new, "first_seen": now})], ignore_index=True)
out.to_csv(OUT, index=False)
print("URLs in the feed:", len(urls), "| new for the fresh set:", len(new), "| total fresh:", len(out))

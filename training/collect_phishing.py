import datetime
import os
import random

import pandas as pd
import requests

BASE = "https://github.com/mitchellkrogza/Phishing.Database/raw/master/"
SOURCES = {
    "phishing_database": (BASE + "phishing-links-ACTIVE.txt", 8000),
}
OUT = "data/own/phishing_collected.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (student research project)"}
os.makedirs("data/own", exist_ok=True)

old = pd.read_csv(OUT)
if "source" not in old.columns:
    old["source"] = "openphish"

known = set(old["url"])
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
added = []

for name, (feed_url, cap) in SOURCES.items():
    try:
        r = requests.get(feed_url, timeout=180, headers=HEADERS)
        r.raise_for_status()
    except requests.RequestException as exc:
        print(name + ": could not download (" + type(exc).__name__ + ")")
        continue
    urls = [x.strip() for x in r.text.splitlines() if x.strip().startswith("http")]
    fresh = [u for u in dict.fromkeys(urls) if u not in known]
    if cap and len(fresh) > cap:
        fresh = random.sample(fresh, cap)
    known.update(fresh)
    added.append(pd.DataFrame({"url": fresh, "first_seen": now, "source": name}))
    print(name + ": " + str(len(urls)) + " URLs in the list, " + str(len(fresh)) + " new added")

out = pd.concat([old] + added, ignore_index=True)
out.to_csv(OUT, index=False)
print("Total collected so far:", len(out))
print(out["source"].value_counts().to_string())
import sys
import warnings

import joblib

from app import ALLOWLIST, model_host, parse_url
from src.predict import THRESHOLD, phishing_probability

warnings.filterwarnings("ignore")
STRICT = float(joblib.load("models/final_model.joblib")["threshold_98"])

URLS = [
    "https://0nlinesbi.com",
    "https://onlinesbi.com",
    "https://paypa1-login.com",
    "https://metamaskloginiiu.webflow.io",
    "https://smkvbastar.ac.in",
    "https://github.com",
    "https://microsoft.com",
    "https://paypal.com.secure-update.net",
    "https://sbi-secure-login.xyz",
    "https://hdfcbank-verify.top",
]

print("Cut-offs: normal", round(THRESHOLD, 3), "| strict", round(STRICT, 3))
print()
print("address".ljust(42) + "phishing score".ljust(16) + "normal".ljust(12) + "strict".ljust(12) + "allowlist")
for u in sys.argv[1:] or URLS:
    try:
        url, raw = parse_url(u)
    except ValueError:
        print(u.ljust(42) + "invalid address")
        continue
    full = url if "://" in url else "https://" + url
    host = model_host(raw)
    p = phishing_probability(full, host)[0]
    print(u[:40].ljust(42) + (str(round(p * 100, 1)) + "%").ljust(16)
          + ("PHISHING" if p >= THRESHOLD else "legit").ljust(12)
          + ("PHISHING" if p >= STRICT else "legit").ljust(12)
          + ("yes" if host in ALLOWLIST else "no"))
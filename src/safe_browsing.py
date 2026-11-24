import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://safebrowsing.googleapis.com/v4/threatMatches:find"


def check_url(url):
    """Ask Google Safe Browsing about one URL.

    Returns a dict with a status:
      "listed"     - Google has this URL on a threat list
      "not_listed" - Google has no record of it (this does NOT mean it is safe)
      "error"      - the check could not be done
    """
    key = os.getenv("SAFE_BROWSING_KEY")
    if not key:
        return {"status": "error", "detail": "API key not found in .env"}

    body = {
        "client": {"clientId": "phishguard-minor-project", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": [
                "MALWARE",
                "SOCIAL_ENGINEERING",
                "UNWANTED_SOFTWARE",
                "POTENTIALLY_HARMFUL_APPLICATION",
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }

    last_error = {"status": "error", "detail": "unknown"}
    for attempt in range(2):
        try:
            response = requests.post(API_URL, params={"key": key}, json=body, timeout=8)
        except requests.RequestException as exc:
            # Print only the error type, never the message: the message can contain the key.
            last_error = {"status": "error", "detail": "Network problem: " + type(exc).__name__}
            time.sleep(1)
            continue

        if response.status_code == 200:
            matches = response.json().get("matches", [])
            if matches:
                threats = sorted({m.get("threatType", "UNKNOWN") for m in matches})
                return {"status": "listed", "threats": threats}
            return {"status": "not_listed"}

        last_error = {"status": "error", "detail": "Google returned HTTP " + str(response.status_code)}
        if response.status_code < 500 and response.status_code != 429:
            break   # a client error will not fix itself on retry
        time.sleep(1)

    return last_error


if __name__ == "__main__":
    tests = [
        "https://www.google.com",
        "https://github.com",
        "https://testsafebrowsing.appspot.com/s/phishing.html",
        "https://testsafebrowsing.appspot.com/s/malware.html",
    ]
    for t in tests:
        print(t)
        print("   ", check_url(t))
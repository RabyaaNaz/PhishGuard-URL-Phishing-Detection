PHISHGUARD - URL BASED PHISHING DETECTION SYSTEM
================================================

HOW TO RUN
1. Double-click start_phishguard.bat
2. Open http://127.0.0.1:5000 in Firefox.
The Firefox extension is in the extension folder. It sends each visited address
only to the website running on this computer (127.0.0.1).

FOLDERS
app.py, serve.py, start_phishguard.bat   website (Flask) and its start file
src\         code the website needs to run
models\      final_model.joblib (final stacked model), allowlist.txt
templates\, static\   web page, style, logo
extension\   Firefox extension (manifest.json, background.js, content.js)
data\        all datasets (described below)
training\    scripts used to build, train and test the models, kept for reading
docs\        report, slides and demo guide

IMPORTANT
- The scripts in training\ are for reading only. Do not run them. Some of them
  would overwrite models\final_model.joblib.
- Google Safe Browsing needs a key in a file called .env (see .env.example).
  The real .env is not part of any shared copy. Without it the machine learning
  verdict still works and the Safe Browsing line says "check not available".
- The model reads the web address only, not the page.

DATA FILES (rows and columns were counted from the files)
Training data
- data\own\phishing_collected.csv: 20,103 phishing addresses (OpenPhish, Phishing.Database).
- data\own\legit_collected.csv: 34,124 legitimate addresses from Tranco-ranked sites.
- data\own\own_features.csv: 39,009 rows, own data with network facts (resolves,
  certificate, hostname).
- data\own\network_cache.csv: 18,335 saved network lookups (domain age, certificate).
- data\clean\urls_clean_v2.csv: 291,081 cleaned public URLs from three sources:
  PhiUSIIL 225,832 (Prasad and Chandra; labels flipped in this file, so 1 = phishing),
  "excel" 56,640 (source not recorded), "external" 8,609 (source not recorded).
- data\clean\urls_clean.csv: 65,345 URLs, the earlier version before PhiUSIIL was
  added ("excel" and "external" only). Replaced by urls_clean_v2.csv.
- data\tranco.csv: Tranco ranking of popular sites. Used for legitimate domains and
  by the website as its list of well-known brand names.
- data\openphish_feed.txt: 300 lines from the OpenPhish feed.
Main model: 98,055 rows (43,770 phishing, 54,285 legitimate), split by site into
67,746 train, 14,682 validation and 15,627 test. It contains own data (39,009),
24,000 synthetic brand lookalikes, 20,000 real bare domains from Tranco, 6,000
synthetic legitimate pages with random IDs and about 9,000 rows from the external file.
The name model used 84,108 public hostnames.

Raw and older files
- data\raw\PhiUSIIL_Phishing_URL_Dataset.csv: original PhiUSIIL file (public dataset).
- data\raw\prepared_dataset.csv: 235,370 rows with PhiUSIIL-style columns. Not used by
  the website.
- data\raw\external_validation.csv: 9,048 rows (columns nr, url, verdict). Source not recorded.
- data\merged_features_final.xlsx: 60,000 rows of address features. Source of the
  "excel" data. Original source not recorded.
- data\dns_feature_94k.xlsx: 94,209 URLs (49,650 phishing, 44,559 legitimate) with
  network features (domain age, DNS, IPs, TTL, name servers). Source not recorded.
  The final model does not use network features.

Fresh data and final test
- data\fresh\final_untouched_phishing_scored.csv: 509 new phishing URLs (OpenPhish,
  5 to 6 November 2026) with model scores.
- data\fresh\final_untouched_legit_scored.csv: 1,727 new legitimate URLs with model scores.
  These rows were never used for training or tuning.
- The other files in data\fresh (legit_fresh, phishing_fresh, legit_scored,
  phishing_scored) are earlier fresh sets used while choosing the model.
  They are not a pure test.

FINAL RESULT (model only, untouched rows)
Strict cut-off (0.873): 420/509 phishing caught = 82.5%, 18/1,727 false alarms = 1.0%
Normal cut-off (0.513): 464/509 phishing caught = 91.2%, 71/1,727 false alarms = 4.1%
The website and the extension use the strict cut-off.

KNOWN LIMITS
The model reads the address only. Labels come from public feeds, and the fresh
phishing comes from one feed (OpenPhish). False alarms seen: sbi.co.in, irctc.co.in,
bankofbaroda.bank.in. Misses seen: en.wikipedia.xyz and some real typos. The domain
details (age, certificate) need a live internet connection and are not part of the
model decision.

SETUP ON ANOTHER COMPUTER (Windows)
1. Install Python 3.13 and Firefox.
2. In this folder run:  python -m venv .venv
3. Then run:  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
4. Double-click start_phishguard.bat and open http://127.0.0.1:5000
Google Safe Browsing is optional. To turn it on, copy .env.example to .env and put
a valid key after SAFE_BROWSING_KEY=. The author's key is not included in this copy.
The large public raw files (data\raw) are not in this zip. The PhiUSIIL dataset is
public (Prasad and Chandra, Mendeley Data, doi 10.17632/shwpxscxy2.2).

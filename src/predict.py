from pathlib import Path

import joblib
import pandas as pd

from src.brand_features import brand_features
from src.common import address_text
from src.features import lexical_features, load_brands
from src.url_features import url_features

BASE = Path(__file__).resolve().parent.parent
_package = joblib.load(BASE / "models" / "final_model.joblib")
NAME_MODEL = _package["name_model"]
MODEL = _package["model"]
TEXT_MODEL = _package.get("text_model")
FEATURES = _package["features"]
THRESHOLD = float(_package["threshold_95"])
STRICT_THRESHOLD = float(_package["threshold_98"])
TOKENS = set(_package.get("brand_tokens", []))
BRANDS = load_brands(str(BASE / "data" / "tranco.csv"))


def strip_extras(full_url):
    # Remove the part after "#" and the part after "?" (tracking codes,
    # search terms, page anchors). The rest of the address is kept.
    return full_url.split("#")[0].split("?")[0]


def phishing_probability(full_url, host):
    full_url = strip_extras(full_url)
    name_f = lexical_features([host], BRANDS).add_prefix("n_").reset_index(drop=True)
    url_f = pd.DataFrame([url_features(full_url)])
    parts = [name_f, url_f]
    if TOKENS:
        parts.append(brand_features([host], TOKENS))
    row = pd.concat(parts, axis=1)
    row["name_score"] = NAME_MODEL.predict_proba([host])[0][1]
    row = row[FEATURES]
    scored = row
    if TEXT_MODEL is not None:
        text_score = TEXT_MODEL.predict_proba([address_text(full_url)])[0][1]
        scored = row.assign(text_score=text_score)
    return float(MODEL.predict_proba(scored)[0][1]), row.iloc[0]


def reasons(row, phishing):
    if not phishing:
        return "The pattern of this address matches normal websites."
    found = []
    if row.get("n_leet_brand_match", 0) == 1:
        found.append("digits replace letters in a well-known brand name")
    elif row.get("n_lookalike_score", 0) >= 85:
        found.append("the name closely resembles a well-known brand")
    if row.get("x_brand_in_sub", 0) == 1:
        found.append("a well-known brand name appears in front of a different domain")
    if row.get("x_brand_in_label", 0) == 1:
        found.append("a well-known brand name is combined with other words")
    if row.get("n_n_keywords", 0) >= 1:
        found.append("the address contains words such as login, secure or verify")
    if row.get("n_n_hyphens", 0) >= 2:
        found.append("the name has several hyphens")
    if row.get("path_entropy", 0) >= 4.5:
        found.append("the path looks random")
    if not found:
        found.append("the overall pattern of the address matches known phishing examples")
    return "This address looks like phishing because " + " and ".join(found[:2]) + "."
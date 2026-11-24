import shutil

import joblib

NAME = "3 Stacked (adds full-address text model)"
package = joblib.load("models/candidates.joblib")
t95, t98 = package["cuts"][NAME]

shutil.copy("models/final_model.joblib", "models/final_model_v3.joblib")
joblib.dump({
    "kind": "stacked",
    "name_model": package["name_model"],
    "brand_tokens": package["brand_tokens"],
    "features": package["features"],
    "text_model": package["text_model"],
    "model": package["stack_gb"],
    "threshold_95": float(t95),
    "threshold_98": float(t98),
}, "models/final_model.joblib")
print("Saved models/final_model.joblib | cut-offs (95%, 98% of real sites passed):", round(float(t95), 3), round(float(t98), 3))
print("The previous model is kept as models/final_model_v3.joblib")
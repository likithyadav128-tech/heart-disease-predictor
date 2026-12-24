"""Use the fitted model's class label for every risk display."""
import base64
import io
import pickle
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = {
    "Voting Ensemble": "voting_ensemble",
    "KNN": "knn",
    "Extra Trees": "extra_trees",
    "Gradient Boosting": "gradient_boosting",
    "Random Forest": "random_forest",
    "Logistic Regression": "logistic_regression",
}
FIELDS = "Age Sex ChestPainType RestingBP Cholesterol FastingBS RestingECG MaxHR ExerciseAngina Oldpeak ST_Slope".split()
CATEGORIES = dict(Sex=["F", "M"], ChestPainType=["NAP","TA","ATA","ASY"],
                  RestingECG=["Normal","LVH","ST"], ExerciseAngina=["N","Y"],
                  ST_Slope=["Up","Flat","Down"])
LIMITS = dict(Age=(20,80), RestingBP=(80,200), Cholesterol=(100,600),
              FastingBS=(0,1), MaxHR=(60,202), Oldpeak=(-2.6,6.2))


@lru_cache
def load(name):
    # Only bundled model files, never uploads.
    if name not in [*MODELS.values(), "scaler"]:
        raise ValueError("Unknown model")
    with (ROOT / "models" / (name + ".pkl")).open("rb") as f:
        fitted = pickle.load(f)
    # Small interactive batches: avoid spawning a worker pool for each click.
    if hasattr(fitted, "n_jobs"):
        fitted.n_jobs = 1
    for member in getattr(fitted, "named_estimators_", {}).values():
        if hasattr(member, "n_jobs"):
            member.n_jobs = 1
    return fitted


@lru_cache
def feature_columns():
    return pd.read_csv(ROOT / "data/X_train.csv", nrows=0).columns


def encode(frame):
    if not set(FIELDS).issubset(frame.columns) or not 1 <= len(frame) <= 2000:
        raise ValueError("Supply 1–2000 rows with all 11 template columns.")
    df = frame[FIELDS].copy()
    for field, allowed in CATEGORIES.items():
        if not df[field].isin(allowed).all():
            raise ValueError(f"Check {field}. Allowed values: {', '.join(allowed)}.")
    for field, bounds in LIMITS.items():
        x = pd.to_numeric(df[field], errors="coerce")
        if not x.between(*bounds).all() or (field != "Oldpeak" and (x % 1 != 0).any()):
            raise ValueError(f"Check {field}. Expected {bounds[0]} to {bounds[1]}.")
        df[field] = x.astype(float)
    df[list(LIMITS)] = load("scaler").transform(df[list(LIMITS)])
    cols = feature_columns()
    return pd.get_dummies(df, columns=list(CATEGORIES), dtype=float).reindex(columns=cols, fill_value=0.0)


def predict(frame, name, explain=False):
    model = load(MODELS[name])
    x = encode(frame)
    labels = model.predict(x)
    scores = model.predict_proba(x)[:, list(model.classes_).index(1)]
    results = [dict(high=bool(label == 1), score=round(float(score)*100, 2), model=name)
               for label, score in zip(labels, scores)]
    if explain and len(x) == 1:
        try:
            import shap
            background = pd.read_csv(ROOT / "data/X_train.csv").sample(12, random_state=42).astype(float)
            def score_fn(a):
                return model.predict_proba(pd.DataFrame(a, columns=x.columns))[:, 1]
            explainer = shap.PermutationExplainer(score_fn, background, seed=42)
            effects = explainer(x, max_evals=123).values[0]
            results[0]["effects"] = [[x.columns[i], round(float(effects[i])*100, 2)]
                                     for i in np.argsort(-abs(effects))[:5]]
        except Exception:
            results[0]["effects"] = []
    return results


def handle(req):
    if req["kind"] == "report":
        source = io.BytesIO(base64.b64decode(req["data"], validate=True))
        if source.getbuffer().nbytes > 5_000_000:
            raise ValueError("Report exceeds 5 MB.")
        source.name = "scan.pdf" if source.getvalue().startswith(b"%PDF") else "scan.png"
        text, _ = extract_text_from_file(source)
        fields = extract_clinical_fields(text)
        return [fields.get(k, (None,))[0] for k in FIELDS]
    if req["kind"] == "batch":
        if len(req["data"]) > 2_000_000:
            raise ValueError("CSV exceeds 2 MB.")
        df = pd.read_csv(io.StringIO(req["data"]), nrows=2001)
        return predict(df, req["model"])
    if req["kind"] not in ("single", "explain"):
        raise ValueError("Unknown assessment request")
    frame = pd.DataFrame([req["data"]], columns=FIELDS)
    return predict(frame, req["model"], explain=req["kind"] == "explain")[0]


def extract_text_from_file(uploaded_file):
    import pdfplumber, pytesseract
    from PIL import Image
    from pdf2image import convert_from_bytes
    """Returns (text, method_used) from an uploaded PDF or image file."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        text = ""
        try:
            import io
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t: text += t + "\n"
        except Exception:
            text = ""

        if len(text.strip()) < 25:
            # Likely a scanned PDF with no text layer — fall back to OCR
            try:
                pages = convert_from_bytes(data, dpi=150, last_page=5, timeout=30)
                ocr_text = ""
                for p in pages:
                    ocr_text += pytesseract.image_to_string(p) + "\n"
                if len(ocr_text.strip()) > len(text.strip()):
                    return ocr_text, "OCR (scanned PDF)"
            except Exception:
                pass
        return text, "PDF text layer"
    else:
        import io
        img = Image.open(io.BytesIO(data))
        text = pytesseract.image_to_string(img)
        return text, "OCR (image)"

def extract_clinical_fields(text):
    """Parses free-text hospital report content and returns a dict of
    field -> (value, matched_snippet). Value is None if not found."""
    t = text

    def search(patterns, cast=str, group=1):
        for pat in patterns:
            m = re.search(pat, t, re.IGNORECASE)
            if m:
                try:
                    return cast(m.group(group).strip()), m.group(0).strip()
                except Exception:
                    continue
        return None, None

    found = {}

    found["Age"] = search([
        r"age\s*/\s*sex\s*[:\-]?\s*(\d{1,3})",
        r"\bage\b\s*[:\-]?\s*(\d{1,3})\s*(?:yrs?|years?)?",
    ], cast=int)

    sex_val, sex_snip = search([
        r"age\s*/\s*sex\s*[:\-]?\s*\d{1,3}\s*/\s*(male|female|m|f)\b",
        r"\bsex\s*[:\-]?\s*(male|female|m|f)\b",
        r"\bgender\s*[:\-]?\s*(male|female|m|f)\b",
    ])
    found["Sex"] = (("M" if sex_val.lower().startswith("m") else "F"), sex_snip) if sex_val else (None, None)

    found["RestingBP"] = search([
        r"blood\s*pressure\s*[:\-]?\s*(\d{2,3})\s*/\s*\d{2,3}",
        r"\bbp\s*[:\-]?\s*(\d{2,3})\s*/\s*\d{2,3}",
        r"resting\s*bp\s*[:\-]?\s*(\d{2,3})",
    ], cast=int)

    found["Cholesterol"] = search([
        r"total\s*cholesterol\s*[:\-]?\s*(\d{2,4})",
        r"s\.?\s*cholesterol\s*[:\-]?\s*(\d{2,4})",
        r"\bcholesterol\s*[:\-]?\s*(\d{2,4})",
    ], cast=int)

    fbs_val, fbs_snip = search([
        r"fasting\s*blood\s*sugar\s*[:\-]?\s*(\d{2,3})",
        r"\bfbs\s*[:\-]?\s*(\d{2,3})",
        r"fasting\s*glucose\s*[:\-]?\s*(\d{2,3})",
    ], cast=int)
    found["FastingBS"] = ((1 if fbs_val > 120 else 0, fbs_snip) if fbs_val is not None else (None, None))

    found["MaxHR"] = search([
        r"max(?:imum)?\s*heart\s*rate\s*(?:achieved)?\s*[:\-]?\s*(\d{2,3})",
        r"peak\s*hr\s*[:\-]?\s*(\d{2,3})",
        r"\bmhr\s*[:\-]?\s*(\d{2,3})",
    ], cast=int)

    ecg_val, ecg_snip = search([
        r"resting\s*ecg\s*[:\-]?\s*(normal|st[- ]?t|lvh|left ventricular hypertrophy)",
        r"\becg\s*[:\-]?\s*(normal|st[- ]?t|lvh|left ventricular hypertrophy)",
    ])
    if ecg_val:
        v = ecg_val.lower()
        norm = "Normal" if v == "normal" else ("LVH" if ("lvh" in v or "ventricular" in v) else "ST")
        found["RestingECG"] = (norm, ecg_snip)
    else:
        found["RestingECG"] = (None, None)

    ang_val, ang_snip = search([
        r"exercise[- ]?induced\s*angina\s*[:\-]?\s*(yes|no|y|n)",
        r"\bangina\s*[:\-]?\s*(yes|no|y|n)\b",
    ])
    found["ExerciseAngina"] = (("Y" if ang_val.lower().startswith("y") else "N", ang_snip) if ang_val else (None, None))

    found["Oldpeak"] = search([
        r"st\s*depression\s*[:\-]?\s*([\d.]+)",
        r"\boldpeak\s*[:\-]?\s*([\d.]+)",
    ], cast=float)

    slope_val, slope_snip = search([
        r"st\s*slope\s*[:\-]?\s*(up|flat|down|upsloping|downsloping)",
    ])
    if slope_val:
        v = slope_val.lower()
        norm = "Up" if "up" in v else ("Down" if "down" in v else "Flat")
        found["ST_Slope"] = (norm, slope_snip)
    else:
        found["ST_Slope"] = (None, None)

    cp_val, cp_snip = search([
        r"chest\s*pain\s*(?:type)?\s*[:\-]?\s*(typical angina|atypical angina|non[- ]?anginal|asymptomatic|typical|atypical)",
    ])
    if cp_val:
        v = cp_val.lower()
        norm = "ATA" if "atypical" in v else ("NAP" if "non" in v else ("ASY" if "asymptomatic" in v else "TA"))
        found["ChestPainType"] = (norm, cp_snip)
    else:
        found["ChestPainType"] = (None, None)

    return found

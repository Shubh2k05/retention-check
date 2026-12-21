"""Student Retention Check: Flask web app. Run train.py first, then:  python app.py"""
import io
import json
import re

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads

MODEL = joblib.load("models/best_model.joblib")
METRICS = json.load(open("models/metrics.json"))
FEATURES = METRICS["features"]
CATEGORICAL = ["Tuition fees up to date", "Debtor", "Scholarship holder"]
ENR = "Curricular units 1st sem (enrolled)"
APP = "Curricular units 1st sem (approved)"
NOE = "Curricular units 1st sem (without evaluations)"
CLASSES = list(MODEL.classes_)
DROP = CLASSES.index("Dropout")
YES_NO = {"yes": 1, "y": 1, "true": 1, "no": 0, "n": 0, "false": 0}


def risk_level(p):
    return "Low risk" if p < 0.25 else "Medium risk" if p < 0.50 else "High risk"


def clean(raw):
    """Turn raw uploaded columns into the model's 9 inputs. Returns (X, bad_row_mask)."""
    lookup = {str(c).strip().lower(): c for c in raw.columns}
    missing = [f for f in FEATURES if f.lower() not in lookup]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing) + ".")
    X = pd.DataFrame({f: raw[lookup[f.lower()]] for f in FEATURES})
    for f in FEATURES:
        text = X[f].astype(str).str.strip().str.lower().str.replace(",", ".", regex=False)
        num = pd.to_numeric(text, errors="coerce")
        if f in CATEGORICAL:
            num = text.map(YES_NO).fillna(num)
            num = num.where(num.isin([0, 1]))
        X[f] = num
    bad = X.isna().any(axis=1) | (X[APP] > X[ENR]) | (X[NOE] > X[ENR])
    return X, bad


def score(raw):
    X, bad = clean(raw)
    out = pd.DataFrame({"dropout_percent": None, "risk_level": "Check values",
                        "predicted_outcome": ""}, index=raw.index)
    if (~bad).any():
        proba = MODEL.predict_proba(X[~bad])
        out.loc[~bad, "dropout_percent"] = (proba[:, DROP] * 100).round(1)
        out.loc[~bad, "risk_level"] = [risk_level(p) for p in proba[:, DROP]]
        out.loc[~bad, "predicted_outcome"] = [CLASSES[i] for i in proba.argmax(axis=1)]
    out["backlogs"] = (X[ENR] - X[APP]).where(~bad)
    return out, bad


def read_upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        raise ValueError("Please choose a CSV file.")
    try:
        raw = pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")
    except Exception:
        raise ValueError("Could not read that file. Please upload a CSV.")
    if raw.empty:
        raise ValueError("The file has no student rows.")
    return raw


@app.route("/")
def check():
    return render_template("check.html", features=FEATURES, page="check", acc=round(METRICS["accuracy"] * 100))


@app.route("/results")
def results():
    return render_template("results.html", m=METRICS, page="results")


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        X, bad = clean(pd.DataFrame([data]))
    except ValueError:
        return jsonify(error="Some answers are missing."), 400
    if bad.iloc[0]:
        return jsonify(error="Please check the answers. Passed or skipped subjects cannot exceed enrolled subjects."), 400
    proba = MODEL.predict_proba(X)[0]
    return jsonify(
        dropout_percent=round(float(proba[DROP]) * 100, 1),
        risk=risk_level(proba[DROP]),
        outcome=CLASSES[int(proba.argmax())],
        backlogs=int(X[ENR].iloc[0] - X[APP].iloc[0]),
        probabilities={c: round(float(p) * 100, 1) for c, p in zip(CLASSES, proba)},
    )


@app.post("/api/batch")
def api_batch():
    try:
        raw = read_upload()
        out, bad = score(raw)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    id_col = next((c for c in raw.columns if re.search(r"\b(id|name|roll|reg\w*)\b", str(c).lower())), None)
    ok = out[~bad]
    rows = []
    for i in out.index[:2000]:
        r = out.loc[i]
        rows.append({
            "row": int(i) + 1,
            "id": "" if id_col is None else str(raw.loc[i, id_col]),
            "percent": None if bad[i] else float(r["dropout_percent"]),
            "risk": r["risk_level"], "outcome": r["predicted_outcome"],
            "backlogs": None if bad[i] else int(r["backlogs"]),
        })
    return jsonify(
        total=len(out), scored=int(len(ok)), has_id=id_col is not None,
        average=None if ok.empty else round(float(ok["dropout_percent"].astype(float).mean()), 1),
        counts={k: int((ok["risk_level"] == k).sum()) for k in ("High risk", "Medium risk", "Low risk")},
        rows=rows, truncated=len(out) > 2000)


@app.post("/api/batch.csv")
def api_batch_csv():
    try:
        raw = read_upload()
        out, _ = score(raw)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    buf = io.StringIO()
    pd.concat([raw, out.drop(columns="backlogs")], axis=1).to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=dropout_results.csv"})


if __name__ == "__main__":
    app.run(debug=False, port=5000)

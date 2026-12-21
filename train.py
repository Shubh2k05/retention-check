"""Trains and compares three models, saves the best one, the metrics and the charts.
Run once:  python train.py
"""
import json, os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

DATA_FILE = "data/students.csv"
FEATURES = [
    "Age at enrollment", "Admission grade", "Tuition fees up to date", "Debtor",
    "Scholarship holder", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]
CATEGORICAL = ["Tuition fees up to date", "Debtor", "Scholarship holder"]
NUMERICAL = [c for c in FEATURES if c not in CATEGORICAL]
COLORS = {"Dropout": "#a8281f", "Enrolled": "#9a6200", "Graduate": "#2f6b3f"}
INK, PAPER = "#221d17", "#fffdf8"

os.makedirs("models", exist_ok=True)
os.makedirs("static/charts", exist_ok=True)


# ---------- 1. Load and clean the data ----------
def load_data():
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
    else:  # first run without a CSV: download from the UCI repository
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=697)
        df = d.data.features.copy()
        df["Target"] = d.data.targets.iloc[:, 0].values
        df.columns = df.columns.str.strip()
        os.makedirs("data", exist_ok=True)
        df.to_csv(DATA_FILE, index=False)
    df.columns = df.columns.str.strip()
    return df.drop_duplicates().dropna(subset=["Target"])


def style():
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "axes.edgecolor": INK,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "grid.color": "#e6dfd0", "font.family": "serif",
        "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13})


def save(name):
    plt.tight_layout()
    plt.savefig(f"static/charts/{name}.png", dpi=130)
    plt.close()


df = load_data()
style()
order = ["Dropout", "Enrolled", "Graduate"]

# ---------- 2. Explore the data (charts) ----------
plt.figure(figsize=(6.2, 4.2))
sns.countplot(data=df, x="Target", order=order, palette=COLORS, hue="Target", legend=False)
plt.title("Student outcomes"); plt.xlabel(""); plt.ylabel("Number of students")
save("outcomes")

plt.figure(figsize=(6.2, 4.2))
sns.histplot(data=df, x="Age at enrollment", bins=20, kde=True, color="#7a1f2b")
plt.title("Age at enrollment"); plt.ylabel("Number of students")
save("age")

plt.figure(figsize=(6.2, 4.2))
sns.countplot(data=df, x="Tuition fees up to date", hue="Target", hue_order=order, palette=COLORS)
plt.xticks([0, 1], ["Not up to date", "Up to date"])
plt.title("Tuition fees and outcome"); plt.xlabel(""); plt.ylabel("Number of students")
plt.legend(title="")
save("tuition")

# ---------- 3. Preprocess and split ----------
X, y = df[FEATURES].copy(), df["Target"].copy()
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), NUMERICAL),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

# ---------- 4. Train the three models ----------
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10,
                                            class_weight="balanced", random_state=42, n_jobs=-1),
}
models = {}
for name, clf in classifiers.items():
    models[name] = Pipeline([("preprocessor", preprocessor), ("classifier", clf)]).fit(X_train, y_train)
    print("Trained", name)

# ---------- 5. Compare the models ----------
results = []
for name, model in models.items():
    p = model.predict(X_test)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p, average="macro", zero_division=0),
        "Recall": recall_score(y_test, p, average="macro", zero_division=0),
        "F1 Score": f1_score(y_test, p, average="macro", zero_division=0),
    })
results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False).reset_index(drop=True)
print(results_df.round(3))

plt.figure(figsize=(6.2, 4.2))
sns.barplot(data=results_df, x="Model", y="F1 Score", color="#7a1f2b")
plt.ylim(0, 1); plt.title("Model comparison (macro F1)"); plt.xlabel(""); plt.xticks(rotation=10)
save("models")

# ---------- 6. Best model: report and confusion matrix ----------
best_name = results_df.loc[0, "Model"]
best = models[best_name]
pred = best.predict(X_test)
labels = list(best.classes_)
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
cm = confusion_matrix(y_test, pred, labels=labels)

plt.figure(figsize=(5.4, 4.4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=False,
            xticklabels=labels, yticklabels=labels, linecolor=PAPER, linewidths=2)
plt.title(f"Confusion matrix: {best_name}"); plt.xlabel("Predicted"); plt.ylabel("Actual")
save("confusion")

# ---------- 7. Save everything the website needs ----------
joblib.dump(best, "models/best_model.joblib")
json.dump({
    "features": FEATURES,
    "best": best_name,
    "n_students": int(len(df)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "outcome_counts": {k: int(v) for k, v in y.value_counts().items()},
    "results": results_df.round(4).to_dict(orient="records"),
    "report": {k: {m: round(float(v), 3) for m, v in report[k].items()}
               for k in labels + ["macro avg"]},
    "accuracy": round(float(report["accuracy"]), 3),
    "labels": labels,
    "confusion": cm.tolist(),
}, open("models/metrics.json", "w"), indent=1)
print("Saved models/best_model.joblib and models/metrics.json. Best model:", best_name)

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def generate_telemetry_dataset(n_samples: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    cpu = rng.integers(15, 101, size=n_samples)
    ram = rng.integers(15, 101, size=n_samples)
    gpu = rng.integers(10, 101, size=n_samples)
    network = rng.integers(10, 101, size=n_samples)

    stress_score = (
        0.42 * cpu
        + 0.28 * ram
        + 0.18 * gpu
        + 0.12 * network
        + np.where((cpu > 85) & (ram > 80), 8.0, 0.0)
        + rng.normal(0, 2.2, size=n_samples)
    )

    overload = (stress_score >= 71.5).astype(int)

    return pd.DataFrame(
        {
            "cpu": cpu,
            "ram": ram,
            "gpu": gpu,
            "network": network,
            "overload": overload,
        }
    )


def main() -> None:
    base_dir = Path(__file__).parent
    csv_path = base_dir / "server_telemetry.csv"
    model_path = base_dir / "overload_model.pkl"

    df = generate_telemetry_dataset(n_samples=6000, seed=42)
    df.to_csv(csv_path, index=False)

    features = ["cpu", "ram", "gpu", "network"]
    X = df[features]
    y = df["overload"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
        ),
    }

    print("=" * 60)
    print("DC-A.I (SMART DATA CENTER) — ML MODEL TRAINING PIPELINE")
    print("=" * 60)
    print(f"Dataset generated : {csv_path.name} ({len(df)} rows)")
    print(
        f"Class balance     : {y.mean() * 100:.1f}% Overload | {(1 - y.mean()) * 100:.1f}% Normal"
    )
    print("-" * 60)
    print("Model Comparison on Held-Out Test Set (20%):")

    results = {}
    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        results[name] = {
            "clf": clf,
            "preds": preds,
            "metrics": {
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "auc": float(auc),
            },
        }
        print(
            f"  {name:<20} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
            f"Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}"
        )

    best_name = max(results, key=lambda k: results[k]["metrics"]["f1"])
    best_model = results[best_name]["clf"]
    best_metrics = results[best_name]["metrics"]
    best_preds = results[best_name]["preds"]

    importances = dict(zip(features, [float(v) for v in best_model.feature_importances_]))

    print("-" * 60)
    print(f"Selected Production Model : {best_name}")
    print("Learned Feature Importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        print(f"- {feat.upper():<7} : {imp * 100:.2f}%")

    print("\nDetailed Classification Report (Random Forest):")
    print(
        classification_report(
            y_test, best_preds, target_names=["Normal", "Overload"]
        )
    )

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "features": features,
        "risk_threshold_pct": 70.0,
        "feature_importances": importances,
        "metrics": best_metrics,
        "training_samples": len(df),
    }

    joblib.dump(artifact, model_path)
    print("=" * 60)
    print(f"Saved trained model artifact to: {model_path.name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
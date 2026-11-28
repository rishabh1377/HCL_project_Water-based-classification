"""AI-Based Water Quality Classification - simulation project.

This program generates a deterministic synthetic dataset, trains a Random Forest
classifier, evaluates it on a held-out test set, and writes the results to CSV,
TXT, JSON, and JOBLIB files. It does not connect to physical sensors.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
SEED = 20261115
CLASS_ORDER = ["Good", "Moderate", "Poor"]
FEATURES = ["pH", "Turbidity_NTU", "TDS_mg_L", "Temperature_C"]


def generate_synthetic_dataset(samples_per_class: int = 400) -> pd.DataFrame:
    """Create balanced, reproducible sensor-like readings for three classes.

    Labels are assigned from the project thresholds described in the report.
    The data are synthetic and are intended only for software demonstration.
    """
    rng = np.random.default_rng(SEED)
    records = []

    # Good: all three selected indicators remain within BIS acceptable limits.
    for _ in range(samples_per_class):
        records.append(
            {
                "pH": rng.uniform(6.6, 8.4),
                "Turbidity_NTU": rng.uniform(0.1, 1.0),
                "TDS_mg_L": rng.uniform(100, 490),
                "Temperature_C": rng.uniform(18, 34),
                "Water_Quality_Class": "Good",
            }
        )

    # Moderate: pH is in range and no selected indicator exceeds its
    # permissible limit, but turbidity and/or TDS exceeds its acceptable limit.
    for _ in range(samples_per_class):
        ph = rng.uniform(6.6, 8.4)
        turbidity = rng.uniform(0.1, 5.0)
        tds = rng.uniform(100, 2000)
        mode = int(rng.integers(0, 3))
        if mode == 0:
            turbidity = rng.uniform(1.05, 5.0)
        elif mode == 1:
            tds = rng.uniform(505, 2000)
        else:
            turbidity = rng.uniform(1.05, 5.0)
            tds = rng.uniform(505, 2000)
        records.append(
            {
                "pH": ph,
                "Turbidity_NTU": turbidity,
                "TDS_mg_L": tds,
                "Temperature_C": rng.uniform(18, 34),
                "Water_Quality_Class": "Moderate",
            }
        )

    # Poor: at least one selected indicator exceeds its permissible limit,
    # or pH is outside the 6.5-8.5 range (for which BIS gives no relaxation).
    for _ in range(samples_per_class):
        ph = rng.uniform(6.6, 8.4)
        turbidity = rng.uniform(0.1, 5.0)
        tds = rng.uniform(100, 2000)
        mode = int(rng.integers(0, 3))
        if mode == 0:
            ph = rng.uniform(5.0, 6.4) if rng.random() < 0.5 else rng.uniform(8.6, 10.0)
        elif mode == 1:
            turbidity = rng.uniform(5.1, 30.0)
        else:
            tds = rng.uniform(2005, 3000)
        records.append(
            {
                "pH": ph,
                "Turbidity_NTU": turbidity,
                "TDS_mg_L": tds,
                "Temperature_C": rng.uniform(18, 34),
                "Water_Quality_Class": "Poor",
            }
        )

    dataset = pd.DataFrame(records)
    dataset = dataset.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return dataset


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate and save simulated sensor data.
    dataset = generate_synthetic_dataset(samples_per_class=400)
    dataset_path = DATA_DIR / "water_quality_simulated_dataset.csv"
    dataset.to_csv(dataset_path, index=False, float_format="%.3f")

    # 2. Separate model inputs and the target class.
    X = dataset[FEATURES]
    y = dataset["Water_Quality_Class"]

    # 3. Keep 25% of the records aside for independent testing.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    # 4. Train a Random Forest model.
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    # 5. Evaluate the model on unseen test records.
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        digits=4,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)

    # 6. Save the trained model and evaluation artefacts.
    model_path = OUTPUT_DIR / "water_quality_random_forest.joblib"
    joblib.dump(model, model_path)

    test_results = X_test.copy()
    test_results["Actual_Class"] = y_test.to_numpy()
    test_results["Predicted_Class"] = y_pred
    test_results["Correct"] = test_results["Actual_Class"] == test_results["Predicted_Class"]
    test_results.to_csv(OUTPUT_DIR / "test_set_predictions.csv", index=False)

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{name}" for name in CLASS_ORDER],
        columns=[f"Predicted_{name}" for name in CLASS_ORDER],
    )
    matrix_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    (OUTPUT_DIR / "classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )

    feature_importance = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)
    feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # 7. Run illustrative live-style predictions for five new input records.
    sample_inputs = pd.DataFrame(
        [
            {"pH": 7.2, "Turbidity_NTU": 0.6, "TDS_mg_L": 320, "Temperature_C": 25.0},
            {"pH": 7.4, "Turbidity_NTU": 3.2, "TDS_mg_L": 850, "Temperature_C": 27.0},
            {"pH": 5.8, "Turbidity_NTU": 0.8, "TDS_mg_L": 280, "Temperature_C": 23.0},
            {"pH": 7.1, "Turbidity_NTU": 8.5, "TDS_mg_L": 600, "Temperature_C": 29.0},
            {"pH": 8.0, "Turbidity_NTU": 0.9, "TDS_mg_L": 2300, "Temperature_C": 30.0},
        ]
    )
    sample_predictions = model.predict(sample_inputs)
    sample_confidence = model.predict_proba(sample_inputs).max(axis=1)
    sample_outputs = sample_inputs.copy()
    sample_outputs["Predicted_Class"] = sample_predictions
    sample_outputs["Model_Confidence"] = sample_confidence
    sample_outputs.to_csv(OUTPUT_DIR / "sample_input_predictions.csv", index=False)

    metrics = {
        "project": "AI-Based Water Quality Classification",
        "dataset_type": "synthetic_simulated_sensor_data",
        "random_seed": SEED,
        "total_records": int(len(dataset)),
        "records_per_class": dataset["Water_Quality_Class"].value_counts().to_dict(),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "model": "RandomForestClassifier",
        "number_of_trees": 200,
        "test_accuracy": float(accuracy),
        "classification_report": report_dict,
        "class_order_confusion_matrix": matrix.tolist(),
        "class_order": CLASS_ORDER,
        "warning": (
            "Results are from synthetic data and do not establish potability or "
            "replace laboratory testing."
        ),
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # 8. Print a compact summary for the user.
    print("AI-BASED WATER QUALITY CLASSIFICATION")
    print("-------------------------------------")
    print(f"Dataset records : {len(dataset)}")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records : {len(X_test)}")
    print(f"Model           : Random Forest (200 trees)")
    print(f"Test accuracy   : {accuracy * 100:.2f}%")
    print("\nCLASSIFICATION REPORT")
    print(report_text)
    print("CONFUSION MATRIX (rows = actual, columns = predicted)")
    print(matrix_df.to_string())
    print("\nSAMPLE PREDICTIONS")
    print(
        sample_outputs.to_string(
            index=False,
            formatters={"Model_Confidence": lambda value: f"{value:.3f}"},
        )
    )
    print(f"\nDataset saved to: {dataset_path}")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

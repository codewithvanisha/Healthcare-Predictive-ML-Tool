
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load evaluation results
results_path = os.path.join(
    BASE_DIR, "model_evaluation_results.csv"
)

if not os.path.exists(results_path):
    print("Evaluation file not found.")
    print("Run train_models.py first.")
    raise SystemExit

df = pd.read_csv(results_path)

print("Model Evaluation Results:")
print(df.to_string(index=False))

# Identify the model-name column
possible_names = [
    "Model", "model", "Algorithm",
    "algorithm", "Model Name"
]

model_col = next(
    (col for col in possible_names if col in df.columns),
    None
)

if model_col is None:
    print("\nCould not identify the model-name column.")
    print("Available columns:", list(df.columns))
    raise SystemExit

# Metrics to plot
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC"
]

# Match metric names regardless of capitalization
column_lookup = {
    col.lower().replace("_", "").replace("-", "").replace(" ", ""): col
    for col in df.columns
}

metric_aliases = {
    "Accuracy": ["accuracy"],
    "Precision": ["precision"],
    "Recall": ["recall"],
    "F1-Score": ["f1score", "f1", "f1scoreweighted"],
    "ROC-AUC": ["rocauc", "rocaucscore"]
}

# Create a comparison graph for each metric
for metric in metrics:

    column = next(
        (
            column_lookup[alias]
            for alias in metric_aliases[metric]
            if alias in column_lookup
        ),
        None
    )

    if column is None:
        print(f"Skipping {metric}: column not found.")
        continue

    values = pd.to_numeric(df[column], errors="coerce")

    # Convert decimal scores to percentages for display
    if values.dropna().between(0, 1).all():
        values = values * 100

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        df[model_col].astype(str),
        values
    )

    plt.title(f"{metric} Comparison of Machine Learning Algorithms")
    plt.xlabel("Machine Learning Algorithm")
    plt.ylabel(f"{metric} (%)")
    plt.ylim(0, 105)
    plt.xticks(rotation=10)

    for bar, value in zip(bars, values):
        if pd.notna(value):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{value:.2f}%",
                ha="center"
            )

    plt.tight_layout()

    filename = f"{metric.lower().replace('-', '_')}_comparison.png"
    output_path = os.path.join(BASE_DIR, filename)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Graph saved: {filename}")

print("\nGraph generation completed.")


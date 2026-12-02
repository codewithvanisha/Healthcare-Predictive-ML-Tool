import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)

# 1. Load the prepared dataset
print("Loading prepared dataset...")
df = pd.read_csv("heart_disease_binary.csv")
print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# 2. Check that the target column exists
if "num" not in df.columns:
    raise ValueError(
        "Target column 'num' was not found. "
        "Please run prepare_dataset.py first and check its output."
    )

# 3. Separate features (X) and target (y)
X = df.drop(columns=["num"]).copy()
y = pd.to_numeric(df["num"], errors="coerce")

# Remove rows where the target is missing
valid_rows = y.notna()
X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

# Convert feature columns to numeric values; invalid values become missing
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Remove columns that contain no usable values
X = X.dropna(axis=1, how="all")
numeric_cols = X.columns.tolist()

if len(numeric_cols) == 0:
    raise ValueError("No usable feature columns were found in the dataset.")

if y.nunique() < 2:
    raise ValueError(
        "The target must contain both classes 0 and 1. "
        "Please check heart_disease_binary.csv."
    )

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Feature columns:", numeric_cols)

# 5. Prepare missing-value handling and scaling
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_cols,
        )
    ]
)

# 6. Define three machine-learning algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    ),
}

results = []
trained_models = {}

# 7. Train and evaluate each model
for name, classifier in models.items():
    print("\n" + "=" * 55)
    print("Training:", name)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }
    results.append(metrics)
    trained_models[name] = model

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Not Indicated", "Indicated"],
            zero_division=0,
        )
    )

    # Save a confusion-matrix graph for this model
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Not Indicated", "Indicated"],
        yticklabels=["Not Indicated", "Indicated"],
    )
    plt.title("Confusion Matrix - " + name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig("confusion_matrix_" + filename + ".png", dpi=150)
    plt.close()

    # Save the trained model
    joblib.dump(model, filename + ".joblib")
    print("Saved model:", filename + ".joblib")

# 8. Save and display model comparison metrics
results_df = pd.DataFrame(results).sort_values(
    by="F1 Score", ascending=False
)
results_df.to_csv("model_evaluation_results.csv", index=False)

print("\n" + "=" * 55)
print("MODEL COMPARISON (sorted by F1 Score)")
print(results_df.to_string(index=False))

# 9. Create a bar chart comparing evaluation metrics
ax = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
].plot(kind="bar", figsize=(12, 6))
ax.set_title("Comparison of Machine Learning Models")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.close()

# 10. Create an ROC curve comparison graph
fig, ax = plt.subplots(figsize=(8, 6))
for name, model in trained_models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.set_title("ROC Curve Comparison")
plt.tight_layout()
plt.savefig("roc_curve_comparison.png", dpi=150)
plt.close()

# 11. Save the feature names and the best model for the web app
joblib.dump(numeric_cols, "feature_names.joblib")
best_model_name = results_df.iloc[0]["Model"]
joblib.dump(trained_models[best_model_name], "best_model.joblib")

print("\nSUCCESS! All three models have been trained.")
print("Best model by F1 Score:", best_model_name)
print("Evaluation results: model_evaluation_results.csv")
print("Comparison graph: model_comparison.png")
print("ROC graph: roc_curve_comparison.png")
print("Confusion-matrix graphs: confusion_matrix_*.png")
print("Best model: best_model.joblib")
print("\nNote: This is an educational dataset model, not a medical diagnosis.")


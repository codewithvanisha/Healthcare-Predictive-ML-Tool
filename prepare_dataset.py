import pandas as pd

print("Starting dataset preparation...")

# Load the downloaded dataset

df = pd.read_csv("heart_disease.csv")

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)
print("Available columns:", df.columns.tolist())

# Check whether the target column exists

if "num" not in df.columns:
    raise ValueError(
        "Target column 'num' was not found. "
        "Check the column names printed above."
    )   

# Convert target to numeric values

df["num"] = pd.to_numeric(df["num"], errors="coerce")

# Remove records with missing target values

df = df.dropna(subset=["num"]).copy()

# Convert target values into binary classes

df["num"] = (df["num"] > 0).astype(int)

# Display the target distribution

print("\nBinary target distribution:")
print(df["num"].value_counts().sort_index())

# Save the prepared dataset

df.to_csv("heart_disease_binary.csv", index=False)

print("\nSUCCESS!")
print("Prepared dataset saved as heart_disease_binary.csv")
print("Final dataset shape:", df.shape)

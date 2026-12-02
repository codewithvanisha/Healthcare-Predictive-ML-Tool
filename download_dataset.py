import pandas as pd
from ucimlrepo import fetch_ucirepo

# Step 1: Download the UCI Heart Disease dataset

print("Downloading the Heart Disease dataset...")

heart_disease = fetch_ucirepo(id=45)

# Step 2: Extract the feature columns

X = heart_disease.data.features

# Step 3: Extract the target column

y = heart_disease.data.targets

# Step 4: Combine features and target

df = pd.concat([X, y], axis=1)

# Step 5: Display the first five records

print("\nFirst five records:")
print(df.head())

# Step 6: Display the dataset dimensions

print("\nDataset Shape:")
print(df.shape)

# Step 7: Display the column names

print("\nColumn Names:")
print(df.columns.tolist())

# Step 8: Save the dataset in the project folder

df.to_csv("heart_disease.csv", index=False)

print("\nDataset downloaded successfully!")
print("Saved as heart_disease.csv")

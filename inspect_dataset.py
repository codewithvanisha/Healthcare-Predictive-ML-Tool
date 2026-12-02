import pandas as pd

# Load the downloaded dataset

df = pd.read_csv("heart_disease.csv")

# Display the first five records

print("FIRST FIVE RECORDS:")
print(df.head())

# Display the number of rows and columns

print("\nDATASET SHAPE:")
print(df.shape)

# Display all column names

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Display the data types

print("\nDATA TYPES:")
print(df.dtypes)

# Count missing values

print("\nMISSING VALUES:")
print(df.isnull().sum())

# Display the target column

print("\nTARGET VALUES:")
print(df.iloc[:, -1].value_counts(dropna=False).sort_index())

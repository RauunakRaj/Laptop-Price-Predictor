import pandas as pd

# Load dataset
df = pd.read_csv("dataset/laptops_cleaned.csv")

# Display first five rows
print("First 5 Rows:")
print(df.head())

# Display dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
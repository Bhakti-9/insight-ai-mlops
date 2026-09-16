import pandas as pd

df = pd.read_csv("data/customer_churn.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())

print("\nChurn distribution:")
print(df["churn"].value_counts())
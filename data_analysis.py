
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/transactions.csv")

# Basic information
print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

# Fraud distribution
print("\nFraud distribution:")
print(df["isFraud"].value_counts())

# Fraud percentage
print("\nFraud percentage:")
print(df["isFraud"].value_counts(normalize=True) * 100)

# Visualize fraud distribution
sns.countplot(data=df, x="isFraud")
plt.title("Fraud vs Non-Fraud Transactions")
plt.xlabel("Fraud (0 = No, 1 = Yes)")
plt.ylabel("Number of Transactions")
plt.show()

# Transaction types
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="type", hue="isFraud")
plt.title("Fraud Distribution by Transaction Type")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

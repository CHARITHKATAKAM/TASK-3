import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("cleaned_house_prices.csv")

print("\nDataset Preview:")
print(df.head())

# -------------------------------
# 1. Histogram - Numerical Features
# -------------------------------
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

df[num_cols].hist(figsize=(12, 8))
plt.suptitle("Distribution of Numerical Features")
plt.tight_layout()
plt.show()

print("\nINSIGHT:")
print("• SalePrice is right-skewed")
print("• Living area values are concentrated in mid range")

# -------------------------------
# 2. Count Plot - Categorical Feature
# -------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x='GarageType', data=df)
plt.title("Garage Type Distribution")
plt.show()

print("\nINSIGHT:")
print("• Attached garages are most common")

# -------------------------------
# 3. Box Plot - Outlier Detection
# -------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(y='SalePrice', data=df)
plt.title("Outliers in SalePrice")
plt.show()

print("\nINSIGHT:")
print("• High-value houses appear as outliers")

# -------------------------------
# 4. Correlation Heatmap
# -------------------------------
plt.figure(figsize=(10, 6))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

print("\nINSIGHT:")
print("• SalePrice strongly correlates with OverallQual and GrLivArea")

# -------------------------------
# 5. Important Features for Prediction
# -------------------------------
print("\nCorrelation with SalePrice:")
print(corr['SalePrice'].sort_values(ascending=False))

# -------------------------------
# 6. Final Summary
# -------------------------------
print("\nEDA SUMMARY:")
print("• Numerical features show skewness")
print("• Outliers exist in SalePrice")
print("• Strong correlations help feature selection")
print("• Dataset is ready for ML modeling")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# 1. Load dataset
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target

# 2. Basic Information
print("--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

print("--- Missing Values ---")
print(df.isnull().sum())
print("\n")

print("--- Descriptive Statistics ---")
print(df.describe())
print("\n")

# 3. Visualizations
plt.style.use('ggplot')
fig, axes = plt.subplots(1, 3, figsize=(18, 5))


# Plot 2: Correlation Heatmap
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="Greens", ax=axes[1], cbar=False)
axes[1].set_title("Feature Correlation Heatmap")

# Plot 3: Geographic Spatial Distribution
scatter = axes[2].scatter(
    df["Longitude"], df["Latitude"], c=df["Price"], 
    cmap="viridis", alpha=0.4, s=df["Population"]/100
)
axes[2].set_title("Geographic House Price Heatmap")
axes[2].set_xlabel("Longitude")
axes[2].set_ylabel("Latitude")
fig.colorbar(scatter, ax=axes[2], label="Price ($100k)")

plt.tight_layout()
plt.show()

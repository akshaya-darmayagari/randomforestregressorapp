import os
import pandas as pd
import pickle
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Load and save raw data
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target
df.to_csv("data/california_housing.csv", index=False)

# Separate features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Hyperparameter Tuning Grid
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [8, 12, None],
    "min_samples_split": [2, 5]
}

# 4. Grid Search
print("Starting Random Forest Regression Tuning (this may take a few moments)...")
grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=3,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_scaled, y_train)

best_model = grid_search.best_estimator_
print("\nOptimal Parameters Selected:")
print(grid_search.best_params_)

# 5. Export artifacts
pickle.dump(best_model, open("models/rf_reg_model.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))

print("\nTuned Random Forest Model Saved Successfully")